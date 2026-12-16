"""Actionable errors shared by human and machine entry points."""


class HubError(Exception):
    def __init__(self, code: str, message: str, location: str = "", hint: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.location = location
        self.hint = hint

    def as_dict(self) -> dict:
        return dict(code=self.code, message=self.message, location=self.location, hint=self.hint)

    def __str__(self) -> str:
        where = f" [{self.location}]" if self.location else ""
        hint = f"\nNext: {self.hint}" if self.hint else ""
        return f"{self.code}{where}: {self.message}{hint}"
