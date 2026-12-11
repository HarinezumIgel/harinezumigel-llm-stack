# Contributing to harinezumigel-llm-stack

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Quick Start

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Make your changes
4. Test thoroughly
5. Commit your changes (`git commit -m 'Add my feature'`)
6. Push to the branch (`git push origin feature/my-feature`)
7. Open a Pull Request

## Development Setup

### Prerequisites

- Python 3.10+
- Docker with NVIDIA Container Toolkit
- pylint (for code quality)

### Local Setup

```bash
# Clone your fork
git clone https://github.com/Harinezumigel/harinezumigel-llm-stack.git
cd harinezumigel-llm-stack

# Create an isolated development environment
python3 -m venv .venv
.venv/bin/pip install pyyaml pylint

# Tests use examples and temporary fixtures, not a live installation
PYTHON=.venv/bin/python ./run_tests.sh
```

For manual CLI testing, follow [INSTALL.md](INSTALL.md) to create a deployment
and use its installed command. Do not create live configuration files just to
run automated tests or point the command symlink into the checkout. The launcher
locates the installation from its resolved path, loads `config/env`, and checks
that `INSTALL_ROOT` matches that location.

## Code Style

### Python Style

- Follow PEP 8
- Use type hints for function signatures
- Maximum line length: 88 characters (Black formatter compatible)
- Use docstrings for all public functions and classes

### Docstring Format

```python
def function_name(arg1: str, arg2: int) -> bool:
    """Brief description of function.

    More detailed description if needed. Explain the purpose,
    not just what the code does.

    Args:
        arg1: Description of arg1
        arg2: Description of arg2

    Returns:
        Description of return value

    Raises:
        ErrorType: When this error occurs

    Safety:
        Include safety notes for destructive operations
    """
```

### Code Organization

- Keep functions focused and single-purpose
- Group related functions in sections with clear headers
- Use dataclasses for configuration structures
- Avoid global state (except `APP` config)

## Testing

### Manual Testing Checklist

Before submitting, test:

- [ ] `--list` displays models correctly
- [ ] Starting a model (new container)
- [ ] Reusing an existing container
- [ ] `--recreate` flag works
- [ ] `--dry-run` previews changes without modifying services (Docker/GPU probes still run)
- [ ] Log viewing (`--show-log`, `--stream-log`)
- [ ] Stopping containers (`--stop`)
- [ ] LiteLLM start/stop
- [ ] Port conflict detection
- [ ] Invalid model name handling
- [ ] Missing configuration file handling

### Test with Different Scenarios

```bash
# Test basic functionality
harinezumigel-llm-stack --list
harinezumigel-llm-stack inference_old --start --dry-run

# Test error handling
harinezumigel-llm-stack nonexistent-model --start

# Test safety features
harinezumigel-llm-stack inference_old --start --recreate --dry-run
harinezumigel-llm-stack all --stop --dry-run
test_configured_models.py --preview
```

Use a configured model with its image and checkpoint downloaded for start previews.
`test_configured_models.py` is installed by setup; actual tests stop configured
services. Keep `--preview` for non-disruptive checks.

## Safety Considerations

This script manages Docker containers and system processes. When contributing:

### Critical Safety Rules

1. **Always respect `dry_run` flag**: Any destructive operation must check `dry_run`
2. **Container scoping**: Match a configured model's Docker-safe name and numeric port suffix; do not use broad prefix matching
3. **Explicit flags**: Destructive operations require explicit user flags (`--recreate`, `--stop`)
4. **Scoped file changes**: Configuration edits require explicit setup consent; log writes and cleanup must stay within managed paths and preserve symlink safeguards
5. **Process safety**: Scope LiteLLM processes to the configured path and signal specific PIDs

### Before Adding Destructive Operations

Ask yourself:
- Does this respect `--dry-run`?
- Is there clear user intent (explicit flag)?
- Are there safety checks to prevent accidents?
- Is the operation scoped appropriately?
- Is there informative output before execution?

## Feature Guidelines

### Adding New Features

1. **Maintain backward compatibility**: Don't break existing workflows
2. **Follow existing patterns**: Use similar code structure to current implementation
3. **Add documentation**: Update README.md and docstrings
4. **Consider dry-run**: New operations should support `--dry-run`
5. **Error handling**: Provide clear error messages

### Features that fit the scope

- Add support for custom Docker networks
- Add JSON output mode for scripting
- Add health check command
- Support additional vLLM parameters

### Features outside scope

- Automatic model downloading (security risk)
- Unrequested configuration rewrites outside the explicit setup workflow
- Silent destructive operations (always require explicit flags)
- Hardcoding configuration values

## Pull Request Process

### PR Checklist

- [ ] Code follows project style guidelines
- [ ] All functions have docstrings
- [ ] Destructive operations respect `--dry-run`
- [ ] Changes are tested manually
- [ ] README.md updated if needed
- [ ] No hardcoded values (use config files)
- [ ] Error messages are clear and helpful

### PR Description Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Performance improvement
- [ ] Code cleanup

## Testing
Describe how you tested the changes

## Related Issues
Fixes #(issue number)

## Additional Notes
Any other relevant information
```

## Common Contribution Areas

### Easy Contributions (Good First Issues)

- Improve error messages
- Add more detailed docstrings
- Fix typos in documentation
- Add usage examples to README
- Improve help text formatting

### Medium Contributions

- Add new CLI flags for existing vLLM parameters
- Improve model directory fuzzy matching
- Add validation for config.yaml
- Add container health checks
- Improve log formatting

### Advanced Contributions

- Implement subcommand-based CLI
- Add Docker Compose support
- Add Kubernetes deployment templates
- Implement model status dashboard
- Add metrics collection

## Bug Reports

### Good Bug Reports Include

1. **Description**: Clear description of the issue
2. **Steps to reproduce**: Exact commands to trigger the bug
3. **Expected behavior**: What should happen
4. **Actual behavior**: What actually happens
5. **Environment**: OS, Python version, Docker version
6. **Logs**: Relevant error messages or logs
7. **Configuration**: Sanitized env and config.yaml (remove secrets!)

### Bug Report Template

````markdown
**Description**
Brief description of the bug

**Steps to Reproduce**
1. Run command: `harinezumigel-llm-stack inference_old --start`
2. Observe behavior

**Expected Behavior**
What should happen

**Actual Behavior**
What actually happens

**Environment**
- OS: Ubuntu 22.04
- Python: 3.10.12
- Docker: 24.0.5
- Script version: commit hash or release

**Logs**
```
Paste relevant logs here
```

**Configuration**
(Sanitized - remove API keys!)
```yaml
Relevant config.yaml snippet
```
````

## Questions and Support

- 💬 Use [Discussions](https://github.com/Harinezumigel/harinezumigel-llm-stack/discussions) for questions
- 🐛 Use [Issues](https://github.com/Harinezumigel/harinezumigel-llm-stack/issues) for bugs
- 📖 Check [README.md](README.md) first
- 🔒 Security issues? See [SECURITY.md](SECURITY.md)

## Code Review Process

### What We Look For

1. **Correctness**: Does it work as intended?
2. **Safety**: Could it cause data loss or unexpected behavior?
3. **Code quality**: Is it readable and maintainable?
4. **Documentation**: Are changes documented?
5. **Testing**: Has it been tested?

### Review Timeline

Review times vary depending on availability. There are no guaranteed turnaround times.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Recognition

Contributors will be recognized in:
- README.md (significant contributions)
- Release notes
- Git commit history

Thank you for contributing! 🎉
