from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_core.tools import BaseTool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_gigachat.chat_models import GigaChat
from langchain_gigachat.embeddings import GigaChatEmbeddings

from prompts import TOOL_SELECTOR_SYSTEM_PROMPT
from tools.registry import ToolsRegistry

_UNSET = object()


class ToolSelectionResult(BaseModel):
    tools: list[str] = Field(
        default_factory=list,
        description="Names of the most relevant tools for the user task.",
    )


class ToolSelector:
    def __init__(
        self,
        llm: GigaChat | None = None,
        registry: ToolsRegistry | None = None,
        threshold: float = 0.35,
        max_candidates: int = 8,
    ):
        self._llm = llm
        self._registry = registry or ToolsRegistry()
        self._threshold = threshold
        self._max_candidates = max_candidates
        self._embeddings = GigaChatEmbeddings()
        self._vector_store = InMemoryVectorStore(self._embeddings)
        self._index_signature: tuple[tuple[str, str], ...] | None = None
        self._selection_chain: RunnableSequence | None = None
        self._rebuild_selection_chain()

    def configure(
        self,
        *,
        llm: GigaChat | None | object = _UNSET,
        registry: ToolsRegistry | None = None,
        threshold: float | None = None,
        max_candidates: int | None = None,
    ) -> "ToolSelector":
        if llm is not _UNSET:
            self._llm = llm
        if registry is not None:
            self._registry = registry
        if threshold is not None:
            self._threshold = threshold
        if max_candidates is not None:
            self._max_candidates = max_candidates

        self._rebuild_selection_chain()
        return self

    def select(self, task: str) -> list[BaseTool]:
        built_in_tools = self._registry.get_built_in()
        task = task.strip()
        if not task:
            return built_in_tools

        self._ensure_vector_db()
        ranked = self._rank_by_embeddings(task)
        if not ranked:
            return built_in_tools

        score_by_name = {name: score for name, score in ranked}
        candidate_tools = self._registry.get_by_names([name for name, _ in ranked])
        if not candidate_tools:
            return built_in_tools
        if len(candidate_tools) <= 1:
            return self._with_built_in_tools(candidate_tools)
        if self._selection_chain is None:
            return self._with_built_in_tools(candidate_tools)

        tools_description = "\n".join(
            (
                f"- {tool.name} (оценка релевантности={score_by_name.get(tool.name, 0.0):.4f}): "
                f"{tool.description}"
            )
            for tool in candidate_tools
        )
        result = self._selection_chain.invoke(
            {
                "task": task,
                "tools_description": tools_description,
                "allowed_names": ", ".join(tool.name for tool in candidate_tools),
            }
        )

        selected_names = [
            name for name in result.tools if name in {tool.name for tool in candidate_tools}
        ]
        if not selected_names:
            # Fallback: keep vector-ranked shortlist if LLM returned nothing useful.
            return self._with_built_in_tools(candidate_tools)
        return self._with_built_in_tools(self._registry.get_by_names(selected_names))

    def _rebuild_selection_chain(self) -> None:
        if self._llm is None:
            self._selection_chain = None
            return

        self._selection_chain = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        TOOL_SELECTOR_SYSTEM_PROMPT,
                    ),
                    (
                        "human",
                        (
                            "Задача пользователя:\n{task}\n\n"
                            "Доступные инструменты:\n{tools_description}\n\n"
                            "Разрешенные имена инструментов: {allowed_names}\n\n"
                            "Выбери наиболее релевантные инструменты для решения задачи."
                        ),
                    ),
                ]
            )
            | self._llm.with_structured_output(ToolSelectionResult)
        )

    def _rank_by_embeddings(self, task: str) -> list[tuple[str, float]]:
        selectable_tools_count = len(self._registry.get_non_built_in())
        if selectable_tools_count == 0:
            return []

        scored_docs = self._vector_store.similarity_search_with_score(
            task,
            k=max(selectable_tools_count, self._max_candidates),
        )
        scored = [
            (doc.metadata["name"], score)
            for doc, score in scored_docs
            if "name" in doc.metadata
        ]

        filtered = [item for item in scored if item[1] >= self._threshold]
        if not filtered:
            # If threshold is too strict, return the best candidate.
            return scored[:1]
        return filtered[: self._max_candidates]

    def _ensure_vector_db(self) -> None:
        signature = self._build_signature()
        if signature == self._index_signature:
            return

        self._vector_store = InMemoryVectorStore(self._embeddings)
        docs = [
            Document(
                id=tool.name,
                page_content=f"{tool.name}. {tool.description}",
                metadata={"name": tool.name},
            )
            for tool in self._registry.get_non_built_in()
        ]
        if docs:
            self._vector_store.add_documents(docs)
        self._index_signature = signature

    def _build_signature(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            sorted(
                (tool.name, (tool.description or "").strip())
                for tool in self._registry.get_non_built_in()
            )
        )

    def _with_built_in_tools(self, tools: list[BaseTool]) -> list[BaseTool]:
        merged_by_name = {tool.name: tool for tool in self._registry.get_built_in()}
        for tool in tools:
            merged_by_name[tool.name] = tool
        return list(merged_by_name.values())
