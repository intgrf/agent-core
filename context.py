from pathlib import Path
from datetime import date

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from prompts import CONTEXT_PROMPT
from project_services import project_services

class PromptBuilder:
    BOOTSTRAP_FILES = ["AGENTS.md", "SOUL.md", "USER.md", "TOOLS.md"]

    def __init__(self, system_prompt: str, workspace: Path):
        self._system_prompt = system_prompt
        self._workspace = workspace
        self._skills = project_services.get_skill_registry(workspace)

    def _build_available_skills_prompt(self) -> str:
        self._skills.update_registry()
        if not self._skills.names:
            return "- No skills available."

        lines: list[str] = []
        for skill_name in self._skills.names:
            metadata = self._skills.get_skill_metadata(skill_name) or {}
            description = metadata.get("description", skill_name).strip() or skill_name
            lines.append(f"- {skill_name}: {description}")
        return "\n".join(lines)

    def build_prompt(self):
        system_prompt = (
            self._system_prompt
            + "\n\n"
            + CONTEXT_PROMPT
            + "\n\nДоступные скиллы:\n{available_skills}"
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                {"role": "system", "content": system_prompt},
                MessagesPlaceholder("messages"),
            ]
        ).partial(
            workspace_path=self._workspace,
            current_date=date.today(),
            available_skills=self._build_available_skills_prompt(),
        )
        return prompt