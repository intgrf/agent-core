from pathlib import Path

from langchain_gigachat.chat_models import GigaChat

from skill_registry import SkillRegistry
from tools.registry import ToolsRegistry
from tools.tool_selector import ToolSelector


class ProjectServices:
    def __init__(self) -> None:
        self.tools_registry = ToolsRegistry()
        self.skill_registry = SkillRegistry()
        self.tool_selector = ToolSelector(registry=self.tools_registry)

    def get_tools_registry(self) -> ToolsRegistry:
        return self.tools_registry

    def get_skill_registry(self, skills_dir: Path) -> SkillRegistry:
        self.skill_registry.set_skills_dir(skills_dir)
        return self.skill_registry

    def get_tool_selector(
        self,
        llm: GigaChat | None = None,
        *,
        threshold: float | None = None,
        max_candidates: int | None = None,
    ) -> ToolSelector:
        self.tool_selector.configure(
            llm=llm,
            registry=self.tools_registry,
            threshold=threshold,
            max_candidates=max_candidates,
        )
        return self.tool_selector


project_services = ProjectServices()

tools_registry = project_services.tools_registry
skill_registry = project_services.skill_registry
tool_selector = project_services.tool_selector
