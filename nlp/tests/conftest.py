def pytest_configure(config):
    config.addinivalue_line("markers", "slow: loads a model or calls an API; excluded from the quick check")
