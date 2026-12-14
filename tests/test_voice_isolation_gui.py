from pathlib import Path
from queue import Queue
import threading
import unittest
from unittest.mock import Mock, patch

from gui_app import RecordingIndicatorGUI


class VoiceIsolationGuiTests(unittest.TestCase):
    def test_cleanup_runs_on_worker_and_dispatches_completion_to_ui(self):
        source = Path("recordings") / "interview.wav"
        output = source.with_name("interview_cleaned.wav")
        ui_thread = threading.get_ident()
        completion = Queue()
        gui = RecordingIndicatorGUI.__new__(RecordingIndicatorGUI)
        gui.root = Mock()
        gui.clean_audio_button = Mock()
        gui.log_message = Mock()

        def clean(input_path, output_path):
            self.assertNotEqual(threading.get_ident(), ui_thread)
            self.assertEqual((Path(input_path), Path(output_path)), (source, output))
            return output

        gui.clean_audio_callback = clean
        gui.schedule_on_main_thread = lambda callback, *args: completion.put((callback, args))

        with (
            patch("gui_app.filedialog.askopenfilename", return_value=str(source)),
            patch("gui_app.filedialog.asksaveasfilename", return_value=str(output)) as save_dialog,
            patch("gui_app.messagebox.showinfo") as saved_message,
        ):
            gui._on_clean_audio_button_press()
            complete, args = completion.get(timeout=5)

            self.assertEqual(args, (output, None))
            self.assertEqual(save_dialog.call_args.kwargs["initialfile"], output.name)
            gui.clean_audio_button.configure.assert_called_once_with(
                text="Cleaning Audio...", state="disabled"
            )
            saved_message.assert_not_called()

            complete(*args)

        gui.clean_audio_button.configure.assert_called_with(text="Clean Audio File", state="normal")
        saved_message.assert_called_once_with(
            "Audio Cleanup Complete", f"Saved cleaned audio to\n{output}", parent=gui.root
        )
