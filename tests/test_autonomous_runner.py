from autonomous_runner import PlantWhisperRunner, INCOMING


def test_runner_creates_workspace_folders():
    runner = PlantWhisperRunner()

    assert INCOMING.exists()
    assert INCOMING.is_dir()
    assert runner.running is False

def test_runner_rejects_file_outside_incoming():
    runner = PlantWhisperRunner()

    result = runner.process_recording("README.md")

    assert result is None

def test_runner_rejects_broken_audio():
    runner = PlantWhisperRunner()

    broken_file = INCOMING / "pytest_broken.wav"
    broken_file.write_text("This is not a valid WAV file")

    result = runner.process_recording(broken_file)

    assert result is None
    assert not broken_file.exists()
