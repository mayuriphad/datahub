import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from datahub.emitter.mce_builder import make_schema_field_urn
from datahub.ingestion.source.sqlmesh.base import SqlmeshSourceBase
from datahub.ingestion.source.sqlmesh.compat import (
    SqlmeshContextType,
    SqlmeshModel,
)
from datahub.ingestion.source.sqlmesh.models import (
    _EffectiveProjectConfig,
)
from datahub.metadata.com.linkedin.pegasus2avro.dataset import (
    DatasetLineageTypeClass,
    UpstreamClass,
    UpstreamLineageClass,
)
from datahub.metadata.schema_classes import (
    FineGrainedLineageClass,
    FineGrainedLineageDownstreamTypeClass,
    FineGrainedLineageUpstreamTypeClass,
)

if TYPE_CHECKING:
    from sqlglot import exp
    from sqlglot.schema import MappingSchema

logger = logging.getLogger(__name__)

# Keeps one long parser error (sqlglot can echo the whole query) from swamping
# the report entry that lists a model's failed columns.
_MAX_REASON_LENGTH = 200
# Columns named per reason in the failure warning; the rest are counted. The
# total is report.num_column_lineage_parse_failures, and
# report.column_lineage_failures keeps a sample of the names.
_MAX_FAILED_COLUMNS_SHOWN = 10
# Reasons named in that warning; each unknown column is its own reason, so a
# wide model with many bad reads would otherwise make one huge entry.
_MAX_FAILURE_REASONS_SHOWN = 10


class _UnknownSourceColumnError(Exception):
    """A traced column reads a column its source doesn't have."""


class _ModelLineageError(Exception):
    """A model's query failed as a whole, so every remaining column fails."""


def _declared_spelling(name: str, declared: Sequence[str]) -> Optional[str]:
    """The declared column ``name`` refers to, ignoring case; None when no
    declared column matches, or more than one does."""
    if name in declared:
        return name
    matches = [c for c in declared if c.lower() == name.lower()]
    return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True)
class _SourceColumnIssue:
    """A column read from a source that its lineage can't be trusted for."""

    name: str
    # A pivot output read from a pivoted table: the column exists, but the
    # trace would point it at a table column of the same name.
    pivot_output: bool = False


def _failure_reason(e: BaseException) -> str:
    lines = str(e).strip().splitlines()
    reason = lines[0].strip() if lines else ""
    if type(e).__module__ == "builtins":
        # Keeps an AttributeError from a sqlglot API change from reading like
        # a problem with the model's SQL. SQLMesh's and sqlglot's own errors
        # already read as SQL problems.
        reason = f"{type(e).__name__}: {reason}" if reason else type(e).__name__
    if not reason:
        return type(e).__name__
    if len(reason) > _MAX_REASON_LENGTH:
        return reason[: _MAX_REASON_LENGTH - 3] + "..."
    return reason


def _sqlmesh_query_cache() -> Optional[Dict[str, object]]:
    """SQLMesh's module-level cache of qualified queries, keyed by model name.

    Looked up by attribute so a sqlmesh without it (or the test stand-ins)
    degrades to "nothing cached" instead of breaking column lineage.
    """
    try:
        from sqlmesh.core import lineage as sqlmesh_lineage
    except ImportError:
        return None
    cache = getattr(sqlmesh_lineage, "CACHE", None)
    return cache if isinstance(cache, dict) else None


def _evict_cached_query(model: "SqlmeshModel") -> None:
    # SQLMesh never evicts this cache, so on a large project it would hold
    # every model's qualified AST for the whole run. Dropping it also keeps a
    # partially qualified query from outliving this source's lenient path.
    cache = _sqlmesh_query_cache()
    if cache is not None:
        cache.pop(str(getattr(model, "name", "")), None)


def _issues_message(issues: Sequence[_SourceColumnIssue]) -> str:
    unknown = sorted({i.name for i in issues if not i.pivot_output})
    pivot_outputs = sorted({i.name for i in issues if i.pivot_output})
    parts = []
    if unknown:
        parts.append(f"Unknown column: {', '.join(unknown)}")
    if pivot_outputs:
        parts.append(
            "PIVOT/UNPIVOT output read from a table can't be traced: "
            + ", ".join(pivot_outputs)
        )
    return "; ".join(parts)


def _pivot_output_names(
    pivot: "exp.Pivot", pre_pivot_columns: Sequence[str]
) -> Set[str]:
    """The pivot's output names, for labelling a failure only.

    sqlglot 30.8, which the sqlmesh extra resolves to, names an aliased IN value
    "'a' AS a_total" instead of a_total, so the aliases are added. They aren't
    accepted as columns: that sqlglot can't trace them either, and would point
    them at every column of the pivoted source.
    """
    from sqlglot import exp

    outputs = set(pivot.output_columns(pre_pivot_columns))
    for field in pivot.fields:
        if isinstance(field, exp.In):
            outputs.update(e.alias for e in field.expressions if e.alias)
    return outputs


def _pivot_consumed_columns(
    pivot: "exp.Pivot", pre_pivot_columns: Sequence[str]
) -> Set[str]:
    """The declared columns a pivot reads, which it doesn't pass through.

    PIVOT reads its aggregations' columns and the FOR column; UNPIVOT reads the
    columns in its IN list. A subquery anywhere in the pivot (such as a PIVOT
    IN list) reads its own sources, so its columns don't count.
    """
    from sqlglot import exp

    if pivot.args.get("unpivot"):
        read_from = [
            e
            for field in pivot.fields
            if isinstance(field, exp.In)
            for e in field.expressions
        ]
    else:
        read_from = [
            *pivot.expressions,
            *(field.this for field in pivot.fields if isinstance(field, exp.In)),
        ]
    consumed: Set[str] = set()
    for expression in read_from:
        for column in expression.find_all(exp.Column):
            if isinstance(column.find_ancestor(exp.Select, exp.Pivot), exp.Select):
                continue
            consumed.add(
                _declared_spelling(column.name, pre_pivot_columns) or column.name
            )
    return consumed


def _chain_knows(
    name: str, chain: Sequence["exp.Pivot"], pre_pivot_columns: Sequence[str]
) -> bool:
    """Whether a pivot chain can produce ``name``: a declared column it may
    pass through, or an output of one of its pivots. Without declared columns
    it can't be told, so the name is taken as known."""
    if not pre_pivot_columns or "*" in pre_pivot_columns:
        return True
    if _declared_spelling(name, pre_pivot_columns) is not None:
        return True
    return any(name in _pivot_output_names(p, pre_pivot_columns) for p in chain) or any(
        name in _pivot_output_names(p, []) for p in chain
    )


def _source_column_issues(
    query: "exp.Expr", schema: "MappingSchema"
) -> Dict[int, "_SourceColumnIssue"]:
    """Columns whose lineage can't be trusted, by node id.

    The check sqlglot's qualify_columns skips under
    ``allow_partial_qualification``, applied to every scope. A column read from
    a CTE or subquery must be one of its outputs: otherwise sqlglot traces it to
    every column that source reads. A column read from a table must match one
    of the table's declared columns, ignoring case: a mis-cased name
    (``"ProductCategory"`` declared as ``PRODUCTCATEGORY``) keeps its edge to
    the declared column, as DataHub's own SQL parser resolves it, while a name
    that matches nothing (a typo) fails instead of pointing at a field that
    doesn't exist. A source with no known columns, or with "*", accepts any
    column.

    A table pivoted where it's read is traced as if the pivot weren't there:
    every column read through it gets an edge to the table column of the same
    name. That's right for the columns the pivot passes through, but a pivot
    output (``a_total`` in ``PIVOT(SUM(v) FOR k IN ('a' AS a_total))``) would
    point at a column the table doesn't have, so those fail too. A pivoted CTE
    or subquery traces through the pivot and only needs the name check. A
    column read through a later pivot of a chain (``PIVOT(...) AS p1
    UNPIVOT(...) AS p2``) fails the same way, as only the first is modelled.

    Like the rest of this check, it only runs on the lenient path: a model
    strict SQLMesh resolves keeps SQLMesh's own answer.

    Columns inside a PIVOT(...) are skipped: qualify_columns only gives them a
    table after its check has run, so sqlglot never checks them, and against
    the post-pivot columns they would all look unknown.
    """
    from sqlglot import exp
    from sqlglot.optimizer.resolver import Resolver
    from sqlglot.optimizer.scope import traverse_scope

    issues: Dict[int, _SourceColumnIssue] = {}
    for scope in traverse_scope(query):
        resolver = Resolver(scope, schema)
        # A table pivoted where it's read stays a source under its own alias,
        # but the columns read through the pivot carry the pivot's alias.
        # Alias -> (source name, the chain up to and including that pivot).
        pivot_aliases: Dict[str, Tuple[str, List[exp.Pivot]]] = {}
        for name, source in scope.sources.items():
            if isinstance(source, exp.Table):
                chain = source.args.get("pivots") or []
                for position, pivot in enumerate(chain):
                    if pivot.alias:
                        pivot_aliases[pivot.alias] = (name, chain[: position + 1])
        for column in scope.columns:
            table = column.table
            if column.find_ancestor(exp.Pivot):
                continue
            if table and table not in scope.sources:
                table, chain = pivot_aliases.get(table, ("", []))
                if len(chain) > 1:
                    # Only the first pivot of a chain is modelled, so every
                    # read through a later one fails; a name the chain doesn't
                    # know at all is still reported as unknown.
                    issues[id(column)] = _SourceColumnIssue(
                        column.name,
                        pivot_output=_chain_knows(
                            column.name,
                            chain,
                            resolver.get_source_columns(table),
                        ),
                    )
                    continue
            if not table:
                continue
            pre_pivot_columns: Sequence[str] = resolver.get_source_columns(table)
            if not pre_pivot_columns or "*" in pre_pivot_columns:
                continue
            source = scope.sources[table]
            # A pivoted CTE reference is an exp.Table under the pivot's alias,
            # so it's told apart from a table by the bare name it reads; a
            # qualified name (db.raw.orders) is a table even beside a CTE
            # called orders.
            # Decided by the name the source reads, not its alias: a table
            # aliased like an unrelated CTE is still a table.
            is_table = isinstance(source, exp.Table) and (
                bool(source.db) or source.name not in scope.cte_sources
            )
            # A pivoted CTE reference is an exp.Table too, so pivots are checked
            # whatever they pivot.
            pivots = (
                source.args.get("pivots") if isinstance(source, exp.Table) else None
            )
            if not pivots:
                if column.name in pre_pivot_columns or (
                    is_table
                    and _declared_spelling(column.name, pre_pivot_columns) is not None
                ):
                    continue
                issues[id(column)] = _SourceColumnIssue(column.name)
                continue
            if not is_table:
                # Like sqlglot: checked against the first pivot's output columns.
                if column.name not in pivots[0].output_columns(pre_pivot_columns):
                    issues[id(column)] = _SourceColumnIssue(
                        column.name,
                        # sqlglot 30.8 can't name an aliased IN value, so say
                        # it's a pivot output rather than an unknown column.
                        pivot_output=column.name
                        in _pivot_output_names(pivots[0], pre_pivot_columns),
                    )
                continue
            consumed = _pivot_consumed_columns(pivots[0], pre_pivot_columns)
            passed_through = [c for c in pre_pivot_columns if c not in consumed]
            # Same rule as an unpivoted table: one declared column, ignoring case.
            if _declared_spelling(column.name, passed_through) is not None:
                continue
            issues[id(column)] = _SourceColumnIssue(
                column.name,
                pivot_output=column.name
                in _pivot_output_names(pivots[0], pre_pivot_columns),
            )
    return issues


class _ModelColumnDependencies:
    """Resolves one model's columns, falling back to a per-column check.

    The strict ``column_dependencies`` call is tried first, so models SQLMesh
    resolves keep exactly SQLMesh's answer. SQLMesh qualifies a model's whole
    query before it traces any column, so one column that doesn't match its
    source ("Unknown column") fails every column of the model. After the first
    failure, the model's columns are traced with ``allow_partial_qualification``
    (which skips that model-wide check) and the check is applied per column
    instead (see ``_source_column_issues``): a column whose lineage reads an
    unknown source column fails with no edges, and the others resolve.

    Only a strict failure that happened before SQLMesh cached a qualified query
    (the model-wide qualification failed) switches the model. A failure after
    that, such as "Cannot find column", belongs to that column alone: the
    strictly qualified query stays cached and the model's other columns keep
    using it. Telling the two apart reads SQLMesh's private query cache; if
    the cache isn't in the shape this code knows, the model stays strict, so
    each column fails on its own as it did before the fallback existed.

    The model stays on this path once switched: SQLMesh caches the qualified
    query per model, and once the partially qualified query is cached a strict
    call would reuse it without any check. The caller evicts the cache entry
    when the model is done.
    """

    def __init__(
        self,
        column_dependencies: Callable[..., Dict[str, Set[str]]],
        sqlmesh_ctx: "SqlmeshContextType",
        model: "SqlmeshModel",
        model_name: str,
    ) -> None:
        self._column_dependencies = column_dependencies
        self._sqlmesh_ctx = sqlmesh_ctx
        self._model = model
        self._model_name = model_name
        self._lenient = False
        # A failure that isn't about one column (render error, ambiguous
        # schema): every remaining column fails with it, without re-running.
        self._model_error: Optional[Exception] = None
        self._model_error_reason = ""
        self._schema: Optional["MappingSchema"] = None
        # The qualified query the unknown-column ids belong to; held so the ids
        # stay valid (and are recomputed if SQLMesh hands back another query).
        self._checked_query: Optional["exp.Expr"] = None
        self._column_issues: Dict[int, _SourceColumnIssue] = {}
        # Unknown columns some traced column's lineage reads.
        # Names, not node ids: they stay valid if SQLMesh hands back a new
        # query for a later column.
        self._traced_unknown_names: Set[str] = set()

    def resolve(self, column: "exp.Column") -> Dict[str, Set[str]]:
        if not self._lenient:
            try:
                return self._column_dependencies(
                    self._sqlmesh_ctx, self._model_name, column
                )
            except Exception as e:
                if self._query_cached(any_model=True) is not False:
                    # Qualification passed and this column alone failed, or
                    # the cache can't tell us; either way, stay strict.
                    raise
                # From here the model's lineage relies on the lenient trace,
                # so keep the strict reason for anyone debugging a mismatch.
                logger.debug(
                    "Strict column lineage failed for %s; tracing its columns with partial qualification",
                    self._model_name,
                    exc_info=e,
                )
                self._lenient = True
        if self._model_error is not None:
            # A new exception per column: re-raising the stored one would grow
            # its traceback with every column of the model.
            raise _ModelLineageError(self._model_error_reason) from self._model_error
        return self._resolve_lenient(column)

    def _resolve_lenient(self, column: "exp.Column") -> Dict[str, Set[str]]:
        # Imported lazily like column_dependencies: sqlmesh is an optional extra.
        from sqlglot import exp
        from sqlmesh.core.dialect import normalize_model_name
        from sqlmesh.core.lineage import lineage

        try:
            root = lineage(
                column,
                self._model,
                trim_selects=False,
                allow_partial_qualification=True,
            )
            # lineage() traces against its cached query in place, so every
            # node expression is part of this tree.
            query = root.source.root()
            if query is not self._checked_query:
                self._column_issues = _source_column_issues(
                    query, self._mapping_schema()
                )
                self._checked_query = query
        except Exception as e:
            if self._query_cached() is False:
                # The query never qualified, so no column of this model can.
                self._model_error = e
                self._model_error_reason = _failure_reason(e)
            raise

        unknown_ids = {
            id(source_column)
            for node in root.walk()
            # A column produced by a UDTF (UNNEST, LATERAL FLATTEN) is traced
            # to the UDTF's input columns, which are in node.source only.
            for traced in (
                (node.expression, node.source)
                if isinstance(node.source, exp.UDTF)
                else (node.expression,)
            )
            for source_column in traced.find_all(exp.Column)
            if id(source_column) in self._column_issues
        }
        self._traced_unknown_names |= {self._column_issues[i].name for i in unknown_ids}
        if unknown_ids:
            # Fail the whole column, not just these sources: an edge set missing
            # an input would read as complete lineage.
            raise _UnknownSourceColumnError(
                _issues_message([self._column_issues[i] for i in unknown_ids])
            )

        parents: Dict[str, Set[str]] = defaultdict(set)
        for node in root.walk():
            if node.downstream:
                continue
            table = node.expression.find(exp.Table)
            if table:
                name = normalize_model_name(
                    table,
                    default_catalog=self._sqlmesh_ctx.default_catalog,
                    dialect=self._model.dialect,
                )
                column_name = exp.to_column(node.name).name
                # A table read accepted ignoring case ("ProductCategory" for a
                # declared PRODUCTCATEGORY) points at the declared column, so
                # the edge names a field the table has even when column URNs
                # keep their case.
                declared = self._declared_columns(table)
                parents[name].add(
                    _declared_spelling(column_name, declared) or column_name
                    if declared
                    else column_name
                )
        return dict(parents)

    def _declared_columns(self, table: "exp.Table") -> Sequence[str]:
        from sqlglot.errors import SchemaError

        try:
            return self._mapping_schema().column_names(table)
        except SchemaError as e:
            # Not a declared table: the trace's own spelling is all there is.
            logger.debug(
                "No declared columns for %s in %s; keeping traced column names",
                table.sql(),
                self._model_name,
                exc_info=e,
            )
            return []

    def untraced_unknown_columns(self) -> List[str]:
        """Unknown source columns no traced column's lineage reads.

        Such a column usually sits in a join condition, a filter or another
        place that feeds no output column; it can also be read by a column
        whose trace failed for another reason. Strict SQLMesh would have
        rejected the model for it.
        """
        return sorted(
            {
                issue.name
                for issue in self._column_issues.values()
                if issue.name not in self._traced_unknown_names
                # A pivot output exists; only a trace through it would be wrong.
                and not issue.pivot_output
            }
        )

    def _mapping_schema(self) -> "MappingSchema":
        if self._schema is None:
            from sqlmesh.core.dialect import normalize_mapping_schema

            self._schema = normalize_mapping_schema(
                self._model.mapping_schema, dialect=self._model.dialect
            )
        return self._schema

    def _query_cached(self, any_model: bool = False) -> Optional[bool]:
        """Whether SQLMesh cached a qualified query for this model.

        None when SQLMesh's cache isn't the dict of ``(id(model), query,
        scope)`` tuples this code knows, so callers can't tell either way.
        """
        cache = _sqlmesh_query_cache()
        if cache is None:
            return None
        entry = cache.get(str(getattr(self._model, "name", "")))
        if entry is None:
            return False
        if not isinstance(entry, tuple) or len(entry) != 3:
            return None
        # SQLMesh ignores entries for another model object. The strict call
        # gets its model from the context, which needn't be this object; the
        # entry is evicted after each model, so any entry under the name is
        # that call's.
        return any_model or entry[0] == id(self._model)


class LineageMixin(SqlmeshSourceBase):
    def _dep_effective(
        self,
        dep_name: str,
        effective: _EffectiveProjectConfig,
        sqlmesh_ctx: "SqlmeshContextType",
    ) -> _EffectiveProjectConfig:
        """Gateway-effective config that owns a dependency.

        Falls back to the caller's config for undeclared deps, where we have no
        better signal. Callers must use this — not their own effective — when
        building a dep's FQN, so the name they filter on is the same name the
        emitted URN is built from.
        """
        dep_model = sqlmesh_ctx.get_model(dep_name)
        return (
            self._effective_for_model(dep_model) if dep_model is not None else effective
        )

    def _resolve_dep_urn(
        self,
        model_name: str,
        dep_name: str,
        effective: _EffectiveProjectConfig,
        sqlmesh_ctx: "SqlmeshContextType",
        record: bool = True,
    ) -> Optional[str]:
        """
        Map a dependency name to the correct DataHub URN using 3-category logic.

        Category 1 — managed model: sqlmesh URN
        Category 2 — declared external (EXTERNAL kind): sqlmesh URN by default,
                      warehouse URN when skip_external_models_in_lineage=True
        Category 3 — undeclared implicit (get_model returns None): warehouse URN

        When the dep's warehouse platform can't be resolved, a warehouse URN would
        name a dataset no connector emits: a skipped external model keeps its
        sqlmesh URN instead, and undeclared or kind-filtered deps return None so
        callers drop the edge.

        For multi-gateway projects: the dep's OWN gateway determines its
        warehouse URN, not the caller's gateway. If the dep is in our model
        map we resolve via _effective_for_model(dep_model); otherwise we
        fall back to the caller's effective (the dep is undeclared and we
        have no better signal).

        ``record`` gates the report counters (category-3 refs and drops for an
        unresolved platform). Table lineage visits each dep exactly once, so it
        records; column lineage revisits the same deps once per column and must
        not inflate the numbers.
        """
        dep_model = sqlmesh_ctx.get_model(dep_name)
        dep_effective = self._dep_effective(dep_name, effective, sqlmesh_ctx)
        dep_fqn = self._build_logical_fqn(dep_name, dep_effective)
        platform_resolved = self._has_resolved_platform(dep_effective)

        if dep_model is None:
            logger.debug(
                "Dep %r not in SQLMesh context; routing lineage to warehouse URN",
                dep_name,
            )
            if not platform_resolved:
                self._record_unresolved_drop(model_name, dep_name, record)
                return None
            if record:
                self.report.num_undeclared_upstream_refs += 1
            return self._make_warehouse_urn(dep_fqn, dep_effective, managed=False)

        is_external = self._is_external(dep_model)
        if (
            is_external
            and self.config.skip_external_models_in_lineage
            and platform_resolved
        ):
            return self._make_warehouse_urn(dep_fqn, dep_effective, managed=False)
        if self._is_filtered_by_kind(dep_model):
            # Excluded from ingestion by model_kind_filter, so no sqlmesh entity
            # was emitted for it. Point at the warehouse table instead of a
            # sqlmesh URN that would dangle.
            if not platform_resolved:
                self._record_unresolved_drop(model_name, dep_name, record)
                return None
            return self._make_warehouse_urn(
                dep_fqn, dep_effective, managed=not is_external
            )
        return self._make_sqlmesh_urn(dep_fqn, dep_effective)

    def _record_unresolved_drop(
        self, model_name: str, dep_name: str, record: bool
    ) -> None:
        # The platform warning says why; this records which edges it cost.
        if record:
            self.report.num_upstreams_dropped_unresolved_platform += 1
            self.report.upstreams_dropped_unresolved_platform.append(
                f"{model_name} -> {dep_name}"
            )

    def _build_upstreams(
        self,
        model: "SqlmeshModel",
        effective: _EffectiveProjectConfig,
        sqlmesh_ctx: "SqlmeshContextType",
    ) -> Optional[UpstreamLineageClass]:
        # Each dep is routed to its URN by _resolve_dep_urn (managed vs declared
        # external vs undeclared taxonomy lives there); here we only drop deps
        # denied by model_name_pattern and build the UpstreamClass list.
        raw_deps: Set[Any] = getattr(model, "depends_on", None) or set()
        if not raw_deps:
            logger.debug(
                "Model %s has no dependencies; skipping lineage",
                getattr(model, "name", "?"),
            )
            return None

        model_name = str(getattr(model, "name", ""))
        upstreams = []
        # raw_deps is a set; sort so upstream ordering (and the emitted MCP) is
        # stable run-to-run rather than dependent on set iteration order.
        for dep in sorted(raw_deps, key=str):
            dep_name = str(dep)
            dep_effective = self._dep_effective(dep_name, effective, sqlmesh_ctx)
            dep_fqn = self._build_logical_fqn(dep_name, dep_effective)
            if not self.config.model_name_pattern.allowed(dep_fqn):
                continue
            dep_urn = self._resolve_dep_urn(
                model_name, dep_name, effective, sqlmesh_ctx
            )
            if dep_urn is None:
                continue
            upstreams.append(
                UpstreamClass(dataset=dep_urn, type=DatasetLineageTypeClass.TRANSFORMED)
            )

        return UpstreamLineageClass(upstreams=upstreams) if upstreams else None

    def _build_column_lineage(
        self,
        model: "SqlmeshModel",
        model_sqlmesh_urn: str,
        effective: _EffectiveProjectConfig,
        sqlmesh_ctx: "SqlmeshContextType",
    ) -> List[FineGrainedLineageClass]:
        try:
            return self._trace_column_lineage(
                model, model_sqlmesh_urn, effective, sqlmesh_ctx
            )
        finally:
            _evict_cached_query(model)

    def _trace_column_lineage(
        self,
        model: "SqlmeshModel",
        model_sqlmesh_urn: str,
        effective: _EffectiveProjectConfig,
        sqlmesh_ctx: "SqlmeshContextType",
    ) -> List[FineGrainedLineageClass]:
        """
        Build column-level lineage using SQLMesh's column_dependencies API.

        SQLMesh parses all SQL through SQLGlot, so column lineage is available natively
        for SQL models without a separate parsing step. Python models have no SQL to
        trace, so they get no column-level lineage.

        Columns fail one at a time: a column whose dependencies can't be resolved is
        skipped and reported with SQLMesh's reason, and the model's other columns
        keep their lineage.

        The first call per model is CPU-expensive (renders Jinja + qualifies full AST);
        SQLMesh caches the result for the model's remaining columns, and the entry is
        evicted once the model is done.
        """
        try:
            # Imported lazily: sqlglot isn't a base dependency (it arrives with sqlmesh).
            from sqlglot import exp
            from sqlmesh.core.lineage import column_dependencies
        except ImportError as e:
            # include_column_lineage defaults on, so a project-wide loss of the
            # feature must be visible — not a per-model debug log. Warn once.
            if not self._warned_column_lineage_unavailable:
                self._warned_column_lineage_unavailable = True
                self.report.warning(
                    title="Column lineage unavailable",
                    message="sqlmesh.core.lineage could not be imported (private API moved in this sqlmesh version); column-level lineage is skipped for the entire run.",
                    exc=e,
                )
            return []

        columns_to_types: Dict[str, Any] = (
            getattr(model, "columns_to_types", None) or {}
        )
        if not columns_to_types:
            return []

        model_name = str(getattr(model, "name", ""))

        # A Python model's query is a placeholder (each column CAST(NULL AS
        # type) from a VALUES row), so it has no column lineage to trace; say
        # that once instead of tracing every column for nothing.
        if getattr(model, "is_python", False) is True:
            self.report.info(
                title="Column lineage not available for Python models",
                message="SQLMesh traces column lineage through SQL only; these Python models have table lineage but no column lineage.",
                context=model_name,
                log=False,
            )
            return []

        resolver = _ModelColumnDependencies(
            column_dependencies=column_dependencies,
            sqlmesh_ctx=sqlmesh_ctx,
            model=model,
            model_name=model_name,
        )
        failed_columns_by_reason: Dict[str, List[str]] = defaultdict(list)
        fine_grained: List[FineGrainedLineageClass] = []
        for col_name in columns_to_types:
            try:
                # Quoted, or sqlglot re-cases the name ("FirstName" -> FIRSTNAME).
                deps: Dict[str, Set[str]] = resolver.resolve(
                    exp.column(col_name, quoted=True)
                )
            except Exception as e:
                reason = _failure_reason(e)
                if reason not in failed_columns_by_reason:
                    # The report keeps only the reason's first line; the full
                    # text (sqlglot's multi-line diagnostics) goes to the debug
                    # log, once per model and reason rather than per column.
                    logger.debug(
                        "Column lineage failed for %s.%s (and any later columns with the same reason)",
                        model_name,
                        col_name,
                        exc_info=e,
                    )
                failed_columns_by_reason[reason].append(col_name)
                continue

            if not deps:
                continue

            downstream_col = self._normalize_column_name(col_name, effective)
            downstream_field_urn = make_schema_field_urn(
                model_sqlmesh_urn, downstream_col
            )

            upstream_field_urns: List[str] = []
            for upstream_model_name, upstream_cols in deps.items():
                dep_name = str(upstream_model_name)
                # Honour model_name_pattern here too; otherwise a model denied
                # at the table-lineage level reappears as a column-lineage edge.
                dep_effective = self._dep_effective(dep_name, effective, sqlmesh_ctx)
                if not self.config.model_name_pattern.allowed(
                    self._build_logical_fqn(dep_name, dep_effective)
                ):
                    continue
                upstream_dataset_urn = self._resolve_dep_urn(
                    model_name,
                    dep_name,
                    effective,
                    sqlmesh_ctx,
                    # Table lineage already recorded this dep once; recording
                    # again per column would multiply the reported numbers by
                    # the column count.
                    record=False,
                )
                if upstream_dataset_urn is None:
                    continue
                # upstream_cols is a set; sort for deterministic URN ordering.
                for upstream_col in sorted(upstream_cols):
                    up_col = self._normalize_column_name(upstream_col, dep_effective)
                    upstream_field_urns.append(
                        make_schema_field_urn(upstream_dataset_urn, up_col)
                    )

            if upstream_field_urns:
                fine_grained.append(
                    FineGrainedLineageClass(
                        upstreamType=FineGrainedLineageUpstreamTypeClass.FIELD_SET,
                        # Sort so the FIELD_SET is stable regardless of the order
                        # upstream models/columns were iterated.
                        upstreams=sorted(upstream_field_urns),
                        downstreamType=FineGrainedLineageDownstreamTypeClass.FIELD,
                        downstreams=[downstream_field_urn],
                    )
                )

        if failed_columns_by_reason:
            self._report_column_lineage_failures(model_name, failed_columns_by_reason)
        untraced_unknown = resolver.untraced_unknown_columns()
        if untraced_unknown:
            self._report_untraced_unknown_columns(model_name, untraced_unknown)

        return fine_grained

    def _report_untraced_unknown_columns(
        self, model_name: str, columns: List[str]
    ) -> None:
        # Strict SQLMesh fails the whole model on these; the per-column check
        # only fails the columns that read them, so one read only in a join or
        # filter would otherwise go unreported.
        shown = ", ".join(columns[:_MAX_FAILED_COLUMNS_SHOWN])
        if len(columns) > _MAX_FAILED_COLUMNS_SHOWN:
            shown += f" +{len(columns) - _MAX_FAILED_COLUMNS_SHOWN} more"
        self.report.warning(
            title="Unknown columns outside column lineage",
            message="The model reads columns its sources don't declare that no traced column's lineage reads, for example in a join or filter. Strict SQLMesh would reject the model for them.",
            context=f"{model_name}: Unknown column: {shown}",
        )

    def _report_column_lineage_failures(
        self, model_name: str, failed_columns_by_reason: Dict[str, List[str]]
    ) -> None:
        # Column lineage is a headline feature (include_column_lineage defaults
        # on), so failures must be visible in the summary — one entry per
        # model, naming the columns and SQLMesh's reason for each.
        details: List[str] = []
        hidden_reasons = hidden_columns = 0
        # Largest reasons first, so the cap hides the rarest ones.
        for reason, columns in sorted(
            failed_columns_by_reason.items(), key=lambda item: (-len(item[1]), item[0])
        ):
            self.report.num_column_lineage_parse_failures += len(columns)
            for col_name in columns:
                self.report.column_lineage_failures.append(f"{model_name}.{col_name}")
            if len(details) >= _MAX_FAILURE_REASONS_SHOWN:
                hidden_reasons += 1
                hidden_columns += len(columns)
                continue
            shown = ", ".join(columns[:_MAX_FAILED_COLUMNS_SHOWN])
            if len(columns) > _MAX_FAILED_COLUMNS_SHOWN:
                shown += f" +{len(columns) - _MAX_FAILED_COLUMNS_SHOWN} more"
            details.append(f"{shown}: {reason}")
        if hidden_reasons:
            details.append(f"+{hidden_reasons} more reasons ({hidden_columns} columns)")
        self.report.warning(
            title="Column lineage extraction failed",
            message="Could not resolve the upstream columns of some columns; they have no column lineage, while the model's other columns keep theirs.",
            context=f"{model_name} ({'; '.join(details)})",
        )
