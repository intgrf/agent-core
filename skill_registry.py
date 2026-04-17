import logging
import re
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


_EXTRACT_METADATA_REGEXP = re.compile(
    r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?",
    re.DOTALL,
)

class SkillRegistry:
    def __init__(self, skills_dir: Path | None = None):
        self._skills_dir = skills_dir
        # mapping: skill name -> skill metadata
        self._registry: dict[str, dict[str, str] | None] = {}

    def set_skills_dir(self, skills_dir: Path) -> "SkillRegistry":
        self._skills_dir = skills_dir
        return self

    @property
    def names(self) -> list[str]:
        return list(self._registry.keys())

    def get_skill_file_path(self, name: str) -> Path:
        """
            Возвращает путь до SKILL.md файла скилла
        """
        if self._skills_dir is None:
            raise ValueError("skills_dir is not configured")
        return self._skills_dir / name / "SKILL.md"

    def _load_skill(self, name: str) -> str:
        """
            Читает из файла и возвращает полный текст скилла
        """
        skill_file_path = self.get_skill_file_path(name)
        if not skill_file_path.exists():
            raise FileNotFoundError(f"File doesn't exist: {skill_file_path}")

        raw_text = skill_file_path.read_text(encoding="utf-8")
        return raw_text

    def _get_short_description(self, name: str) -> str:
        """
            Возвращает краткое описание скилла из метаданных
        """
        metadata = self._registry.get(name)
        if metadata and metadata.get("description"):
            return metadata["description"]
        return name

    def _extract_description(self, content: str) -> str:
        """
            Извлекает из исходного текста скилла детальное описание без метаданных
        """
        if not content.startswith("---"):
            return content
        match = _EXTRACT_METADATA_REGEXP.match(content)
        if match:
            return content[match.end():].strip()
        return content

    def get_skill_metadata(self, name: str) -> dict[str, str] | None:
        """
            Возвращает метаданные скилла (YAML часть SKILL.md)
        """
        content = self._load_skill(name)
        if not content or not content.startswith("---"):
            return None
        match = _EXTRACT_METADATA_REGEXP.match(content)
        if not match:
            return None
        parsed = yaml.safe_load(match.group(1))
        if not isinstance(parsed, dict):
            return None
        return {str(key): str(value) for key, value in parsed.items()}

    def load_skills_for_prompt(self, skill_names: list[str]) -> str:
        """
            Возвращает описание скиллов для промпта
        """
        parts: list[str] = []
        for name in skill_names:
            try:
                markdown = self._load_skill(name)
            except FileNotFoundError:
                logger.warning(f"Skill file not found for {name}, skipping")
                continue
            parts.append(f"### Skill: {name}\n\n{self._extract_description(markdown)}")
        return "\n\n---\n\n".join(parts)

    def update_registry(self):
        """
            Обновляет registry, проходясь по директории skills
        """
        self._registry.clear()
        if self._skills_dir is None or not self._skills_dir.is_dir():
            return
        for sub_dir in sorted(self._skills_dir.iterdir()):
            if not sub_dir.is_dir():
                continue

            try:
                skill_name = sub_dir.name
                skill_metadata = self.get_skill_metadata(skill_name)
                self._registry[skill_name] = skill_metadata
            except FileNotFoundError:
                continue

    def register(self, name: str, description: str | None = None):
        """
            Добавляет новый скилл с заданным именем
            Подгружает его метаданные из SKILL.md
        """
        if description:
            skill_metadata = {
                "name": name,
                "description": description
            }
            self._registry[name] = skill_metadata
        else:
            try:
                skill_metadata = self.get_skill_metadata(name)
                self._registry[name] = skill_metadata
            except FileNotFoundError as e:
                logger.error(f"Failed to register skill '{name}': {e}", exc_info=True)

    def create_new_skill(
        self,
        name: str,
        description: str,
        markdown_content: str
    ):
        """
            Создает и регистрирует новый скилл
            Сохраняет в skills_dir/name/SKILL.md
        """
        md_file_path = self.get_skill_file_path(name)
        if md_file_path.exists():
            raise FileExistsError(
                f"File {md_file_path} already exists, unable to create skill"
            )

        skill_dir = md_file_path.parent
        skill_dir.mkdir(parents=True, exist_ok=True)

        skill_metadata = {
            "name": name,
            "description": description,
        }
        metadata_str = yaml.safe_dump(skill_metadata, sort_keys=False).strip()
        full_text = f"---\n{metadata_str}\n---\n\n{markdown_content}"
        md_file_path.write_text(data=full_text, encoding="utf-8")
        self._registry[name] = skill_metadata

    def get_full_description(self, name: str) -> str:
        """
            Возвращает полное описание скилла
        """
        try:
            raw_text = self._load_skill(name)
        except FileNotFoundError as e:
            return f"Failed to load full description: {e}"
        full_description = self._extract_description(raw_text)
        return full_description

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __len__(self) -> int:
        return len(self._registry)

    def __repr__(self) -> str:
        return f"SkillRegistry(skills={self.names})"
