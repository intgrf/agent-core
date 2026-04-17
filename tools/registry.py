from langchain_core.tools import BaseTool


class ToolsRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._built_in_names: set[str] = set()

    def register(
        self,
        tools: BaseTool | list[BaseTool],
        *,
        built_in: bool = False,
    ) -> "ToolsRegistry":
        items = [tools] if isinstance(tools, BaseTool) else tools
        for tool in items:
            self._tools[tool.name] = tool
            if built_in:
                self._built_in_names.add(tool.name)
            else:
                self._built_in_names.discard(tool.name)
        return self

    def register_built_in(self, tools: BaseTool | list[BaseTool]) -> "ToolsRegistry":
        return self.register(tools, built_in=True)

    def get(self, name: str) -> BaseTool:
        return self._tools[name]

    def get_all(self) -> list[BaseTool]:
        return list(self._tools.values())

    def get_built_in(self) -> list[BaseTool]:
        return [t for n, t in self._tools.items() if n in self._built_in_names]

    def get_non_built_in(self) -> list[BaseTool]:
        return [t for n, t in self._tools.items() if n not in self._built_in_names]

    def get_by_names(self, names: list[str]) -> list[BaseTool]:
        return [self._tools[n] for n in names if n in self._tools]

    def get_all_except(self, exclude: set[str]) -> list[BaseTool]:
        return [t for n, t in self._tools.items() if n not in exclude]

    @property
    def names(self) -> list[str]:
        return list(self._tools.keys())

    @property
    def built_in_names(self) -> list[str]:
        return [name for name in self._tools if name in self._built_in_names]

    def get_tools_description(
        self,
        exclude: set[str] | None = None,
    ) -> str:
        exclude = exclude or set()
        return "\n".join(
            f"- {name}: {t.description}"
            for name, t in self._tools.items()
            if name not in exclude
        )

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        return f"ToolsRegistry(tools={self.names})"