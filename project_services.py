from typing import Any
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_gigachat.chat_models import GigaChat

from skill_registry import SkillRegistry
from tools.registry import ToolsRegistry
from tools.tool_selector import ToolSelector

_UNSET = object()


class ProjectServices:
    def __init__(self) -> None:
        self.tools_registry = ToolsRegistry()
        self.skill_registry = SkillRegistry()
        self._llm: GigaChat | None = None
        self._llm_kwargs: dict[str, Any] = {}
        self._selected_tool_names: list[str] = []
        self.tool_selector = ToolSelector(
            llm=self._llm,
            registry=self.tools_registry,
        )

    def get_tools_registry(self) -> ToolsRegistry:
        return self.tools_registry

    def get_skill_registry(self, skills_dir: Path) -> SkillRegistry:
        self.skill_registry.set_skills_dir(skills_dir)
        return self.skill_registry

    def get_llm(self) -> GigaChat | None:
        return self._llm

    def get_llm_config(self) -> dict[str, Any]:
        return dict(self._llm_kwargs)

    def set_llm(self, llm: GigaChat | None) -> GigaChat | None:
        self._llm = llm
        self.tool_selector.configure(
            llm=self._llm,
            registry=self.tools_registry,
        )
        return self._llm

    def configure_llm(self, **kwargs: Any) -> GigaChat:
        self._llm_kwargs.update(kwargs)
        self._llm = GigaChat(**self._llm_kwargs)
        self.tool_selector.configure(
            llm=self._llm,
            registry=self.tools_registry,
        )
        return self._llm

    def replace_llm_config(self, **kwargs: Any) -> GigaChat:
        self._llm_kwargs = dict(kwargs)
        self._llm = GigaChat(**self._llm_kwargs)
        self.tool_selector.configure(
            llm=self._llm,
            registry=self.tools_registry,
        )
        return self._llm

    def clear_llm(self) -> None:
        self._llm_kwargs.clear()
        self.set_llm(None)

    def get_tool_selector(
        self,
        llm: GigaChat | None | object = _UNSET,
        *,
        threshold: float | None = None,
        max_candidates: int | None = None,
    ) -> ToolSelector:
        effective_llm = self._llm if llm is _UNSET else llm
        self.tool_selector.configure(
            llm=effective_llm,
            registry=self.tools_registry,
            threshold=threshold,
            max_candidates=max_candidates,
        )
        return self.tool_selector

    def select_tools(self, task: str) -> list[BaseTool]:
        tools = self.get_tool_selector().select(task)
        self._selected_tool_names = [tool.name for tool in tools]
        return tools

    def get_selected_tool_names(self) -> list[str]:
        if self._selected_tool_names:
            return list(self._selected_tool_names)
        return [tool.name for tool in self.tools_registry.get_built_in()]

    def get_selected_tools(self) -> list[BaseTool]:
        return self.tools_registry.get_by_names(self.get_selected_tool_names())

    def set_selected_tool_names(self, names: list[str]) -> list[BaseTool]:
        tools = self._resolve_tools_by_names(names)
        self._selected_tool_names = [tool.name for tool in self._merge_with_built_in_tools(tools)]
        return self.get_selected_tools()

    def set_selected_tools(self, tools: BaseTool | list[BaseTool]) -> list[BaseTool]:
        items = [tools] if isinstance(tools, BaseTool) else tools
        self._selected_tool_names = [
            tool.name for tool in self._merge_with_built_in_tools(items)
        ]
        return self.get_selected_tools()

    def clear_selected_tools(self) -> list[BaseTool]:
        self._selected_tool_names = []
        return self.get_selected_tools()

    def _resolve_tools_by_names(self, names: list[str]) -> list[BaseTool]:
        unknown_names = [name for name in names if name not in self.tools_registry]
        if unknown_names:
            unknown = ", ".join(sorted(unknown_names))
            raise KeyError(f"Unknown tools: {unknown}")
        return self.tools_registry.get_by_names(names)

    def _merge_with_built_in_tools(self, tools: list[BaseTool]) -> list[BaseTool]:
        merged_by_name = {
            tool.name: tool for tool in self.tools_registry.get_built_in()
        }
        for tool in tools:
            merged_by_name[tool.name] = tool
        return list(merged_by_name.values())


project_services = ProjectServices()

tools_registry = project_services.tools_registry
skill_registry = project_services.skill_registry
tool_selector = project_services.tool_selector
