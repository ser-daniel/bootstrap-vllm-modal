# Contributing to bootstrap-modal-vllm

Thank you for your interest in contributing to bootstrap-modal-vllm! We welcome contributions from the community and are grateful for your support.

## 🤝 Code of Conduct

By participating in this project, you agree to maintain a respectful and inclusive environment. We expect all contributors to:

- Be respectful and considerate of others
- Welcome newcomers and help them get started
- Focus on constructive feedback
- Accept gracefully when others disagree
- Prioritize the community's best interests

## 🚀 How Can I Contribute?

### Reporting Bugs

Before creating a bug report, please check the existing issues to avoid duplicates.

**When reporting a bug, include:**

- A clear, descriptive title
- Detailed steps to reproduce the issue
- Expected vs actual behavior
- Your environment (OS, Python version, Modal version)
- Model configuration (MODEL_NAME, settings)
- Error messages and logs
- Minimal code example to reproduce

**Example:**
```
**Bug:** Out of memory error with Llama 3.1 8B

**Environment:**
- OS: Ubuntu 22.04
- Python: 3.11
- Modal: 0.65.0
- GPU: A100 40GB

**Configuration:**
- MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
- MAX_MODEL_LEN=131072
- GPU_MEMORY_UTILIZATION=0.95

**Steps to reproduce:**
1. Deploy with above config
2. Send request with 100k context

**Error:**
CUDA out of memory...
```

### Suggesting Enhancements

We love new ideas! When suggesting enhancements:

- Use a clear, descriptive title
- Provide a detailed description of the proposed feature
- Explain why this would be useful to most users
- Provide examples of how it would work
- Consider implementation complexity

### Adding New Model Configurations

Want to add a configuration for a new model? Great! Please:

1. Test the configuration thoroughly
2. Create an example config file in `examples/`
3. Document GPU requirements and memory usage
4. Add performance benchmarks if possible
5. Update EXAMPLES.md with the new model

### Improving Documentation

Documentation improvements are always welcome:

- Fix typos or clarify confusing sections
- Add examples for common use cases
- Improve API documentation
- Translate documentation (if multilingual support is added)

## 🛠️ Development Setup

### Prerequisites

- Python 3.11 or higher
- Modal CLI installed and authenticated
- Git

### Setting Up Your Development Environment

1. **Fork the repository** on GitHub

2. **Clone your fork:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/bootstrap-modal-vllm.git
   cd bootstrap-modal-vllm
   ```

3. **Add upstream remote:**
   ```bash
   git remote add upstream https://github.com/misthedge/bootstrap-modal-vllm.git
   ```

4. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

5. **Install dependencies:**
   ```bash
   pip install -e ".[dev]"
   ```

6. **Install pre-commit hooks:**
   ```bash
   pre-commit install
   ```

### Making Changes

1. **Create a new branch:**
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b fix/your-bug-fix
   ```

2. **Make your changes:**
   - Follow the code style guidelines (see below)
   - Add tests if applicable
   - Update documentation as needed

3. **Test your changes:**
   ```bash
   # Run tests
   pytest
   
   # Test deployment locally
   modal run src/bootstrap_modal_vllm/api.py::main
   
   # Deploy to Modal
   modal deploy src/bootstrap_modal_vllm/api.py
   ```

4. **Commit your changes:**
   ```bash
   git add .
   git commit -m "feat: add support for new model"
   # or
   git commit -m "fix: resolve memory leak in batch processing"
   ```

   **Commit message format:**
   - `feat:` - New feature
   - `fix:` - Bug fix
   - `docs:` - Documentation changes
   - `style:` - Code style changes (formatting, etc.)
   - `refactor:` - Code refactoring
   - `test:` - Adding or updating tests
   - `chore:` - Maintenance tasks

5. **Push to your fork:**
   ```bash
   git push origin feature/your-feature-name
   ```

6. **Create a Pull Request** on GitHub

## 📝 Code Style Guidelines

### Python Code

- Follow [PEP 8](https://pep8.org/) style guide
- Use type hints where possible
- Maximum line length: 88 characters (Black formatter)
- Use descriptive variable and function names
- Add docstrings to all functions and classes

**Example:**
```python
def create_chat_prompt(
    user_message: str,
    system_message: str | None = None,
) -> list[dict]:
    """
    Create a chat prompt with optional system message.

    Args:
        user_message: The user's message
        system_message: Optional system message (uses default if None)

    Returns:
        List of messages formatted for chat completion

    Example:
        >>> create_chat_prompt("Hello")
        [{"role": "user", "content": "Hello"}]
    """
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": user_message})
    return messages
```

### Code Organization

- Keep functions focused and single-purpose
- Extract complex logic into separate functions
- Use meaningful variable names (no `x`, `y`, `temp`)
- Add comments for complex algorithms
- Group related functionality together

### Documentation

- Use clear, concise language
- Include code examples
- Document edge cases and gotchas
- Keep README and EXAMPLES.md up to date
- Add inline comments for complex logic

## 🧪 Testing

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_api.py

# Run with coverage
pytest --cov=bootstrap_modal_vllm
```

### Writing Tests

- Add tests for new features
- Add tests for bug fixes
- Use descriptive test names
- Test edge cases
- Mock external dependencies

**Example:**
```python
def test_create_chat_prompt_with_system_message():
    """Test chat prompt creation with custom system message."""
    result = create_chat_prompt("Hello", system_message="You are helpful")
    
    assert len(result) == 2
    assert result[0]["role"] == "system"
    assert result[0]["content"] == "You are helpful"
    assert result[1]["role"] == "user"
    assert result[1]["content"] == "Hello"
```

## 📋 Pull Request Process

1. **Update documentation** if you're changing functionality
2. **Add tests** for new features
3. **Ensure all tests pass** locally
4. **Update EXAMPLES.md** if adding new use cases
5. **Describe your changes** clearly in the PR description
6. **Link related issues** using "Fixes #123" or "Closes #456"
7. **Wait for review** - maintainers will review your PR

### PR Description Template

```markdown
## Description
Brief description of what this PR does.

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Documentation update
- [ ] Performance improvement
- [ ] Code refactoring

## Changes Made
- Change 1
- Change 2
- Change 3

## Testing
Describe how you tested your changes.

## Related Issues
Fixes #123

## Checklist
- [ ] Code follows project style guidelines
- [ ] Tests added/updated
- [ ] Documentation updated
- [ ] All tests passing
- [ ] Pre-commit hooks passing
```

## 🎯 Areas Where We Need Help

We'd especially love contributions in these areas:

### High Priority
- [ ] Performance benchmarks for different models
- [ ] Cost optimization strategies
- [ ] More model configuration examples
- [ ] Integration examples (Langchain, LlamaIndex, etc.)
- [ ] Error handling improvements

### Medium Priority
- [ ] Additional prompt templates
- [ ] Monitoring/observability examples
- [ ] Load testing scripts
- [ ] CI/CD pipeline improvements
- [ ] Multi-modal model support

### Nice to Have
- [ ] Web UI for testing
- [ ] OpenAI-compatible API wrapper
- [ ] Automated model benchmarking
- [ ] Docker deployment option
- [ ] Kubernetes deployment guides

## 💡 Feature Request Guidelines

When proposing new features:

1. **Check existing issues** to avoid duplicates
2. **Explain the use case** - why is this needed?
3. **Provide examples** - how would it work?
4. **Consider scope** - does it fit the project's goals?
5. **Think about implementation** - is it feasible?

## 🐛 Bug Report Template

```markdown
**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
Steps to reproduce the behavior:
1. Configure with '...'
2. Send request with '...'
3. See error

**Expected behavior**
What you expected to happen.

**Actual behavior**
What actually happened.

**Environment**
- OS: [e.g., Ubuntu 22.04]
- Python version: [e.g., 3.11]
- Modal version: [e.g., 0.65.0]
- Model: [e.g., meta-llama/Llama-3.2-3B-Instruct]

**Configuration**
```env
MODEL_NAME=...
MAX_MODEL_LEN=...
# etc.
```

**Error logs**
```
Paste relevant logs here
```

**Additional context**
Any other context about the problem.
```

## 📞 Getting Help

- **Questions?** Open a [GitHub Discussion](https://github.com/misthedge/bootstrap-modal-vllm/discussions)
- **Found a bug?** Open an [Issue](https://github.com/misthedge/bootstrap-modal-vllm/issues)
- **Want to chat?** Join our community (if we have one)

## 📜 License

By contributing, you agree that your contributions will be licensed under the MIT License.

## 🙏 Thank You!

Every contribution, no matter how small, is valuable. Thank you for helping make bootstrap-modal-vllm better!

---

**Happy coding! 🚀**