def test_scaffold_modules_import():
    import bot
    import engine
    import inference
    import main

    assert bot.__name__ == "bot"
    assert engine.__name__ == "engine"
    assert inference.__name__ == "inference"
    assert main.__name__ == "main"
