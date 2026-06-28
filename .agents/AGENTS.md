# Workspace Agent Rules

## Python Virtual Environment
- **Always** use the `.venv` (virtual environment) when executing Python code, installing packages, or running tests.
- Because the OS is Windows, specifically use the full path to the executables:
  - `.venv\Scripts\python.exe`
  - `.venv\Scripts\pip.exe`
  - `.venv\Scripts\pytest.exe`
- Never run bare `python`, `pip`, or `pytest` commands as they will fail or pollute the global environment.
