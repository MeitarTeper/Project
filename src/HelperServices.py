


from matplotlib.path import Path


channels_dict = {120: "G8", 119: "G12", 118: "G11", 117: "G10", 116: "G9", 115: "H12", 114: "H11", 113: "H10",
                 112: "H9", 111: "J12", 110: "J11", 109: "J10", 108: "H8", 107: "K11", 106: "K10", 105: "L10",
                 104: "J9", 103: "K9", 102: "L9", 101: "M9", 100: "J8", 99: "K8", 98: "L8", 97: "M8", 96: "J7",
                 95: "K7", 94: "L7", 93: "M7", 92: "H7", 91: "G7", 90: "H6", 89: "M6", 88: "L6", 87: "K6", 86: "J6",
                 85: "M5", 84: "L5", 83: "K5", 82: "J5", 81: "M4", 80: "L4", 79: "K4", 78: "H5", 77: "L3", 76: "K3",
                 75: "K2", 74: "J4", 73: "J3", 72: "J2", 71: "J1", 70: "H4", 69: "H3", 68: "H2", 67: "H1", 66: "G4",
                 65: "G3", 64: "G2", 63: "G1", 62: "G5", 61: "G6", 60: "F5", 59: "F1", 58: "F2", 57: "F3", 56: "F4",
                 55: "E1", 54: "E2", 53: "E3", 52: "E4", 51: "D1", 50: "D2", 49: "D3", 48: "E5", 47: "C2", 46: "C3",
                 45: "B3", 44: "D4", 43: "C4", 42: "B4", 41: "A4", 40: "D5", 39: "C5", 38: "B5", 37: "A5", 36: "D6",
                 35: "C6", 34: "B6", 33: "A6", 32: "E6", 31: "F6", 30: "E7", 29: "A7", 28: "B7", 27: "C7", 26: "D7",
                 25: "A8", 24: "B8", 23: "C8", 22: "D8", 21: "A9", 20: "B9", 19: "C9", 18: "E8", 17: "B10", 16: "C10",
                 15: "C11", 14: "D9", 13: "D10", 12: "D11", 11: "D12", 10: "E9", 9: "E10", 8: "E11", 7: "E12", 6: "F9",
                 5: "F10", 4: "F11", 3: "F12", 2: "F8", 1: "F7"}

def get_ch_from_id(id):
    return [key for key, value in channels_dict.items() if value == id][0] - 1

def select_file(dir_suffix: str, file_types: list[tuple[str, str]], multiple: bool = False):
    """
    Open a file dialog to select a file or multiple files.
    Parameters:
    -----------
    dir_suffix : str
        Subdirectory under the project root to open the dialog in.
    file_types : list of tuples
        List of (label, pattern) tuples for file types to filter in the dialog.
    multiple : bool, optional
        Whether to allow selecting multiple files.
    """
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    from tkinter import Tk, filedialog
    

    try:
        root = Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        root.update()
        initial_dir = PROJECT_ROOT / dir_suffix
        initial_dir.mkdir(parents=True, exist_ok=True)  # ensure it exists
        title = "Select file" + ("s" if multiple else "")

        if multiple:
            paths = filedialog.askopenfilenames(
                parent=root,
                title=title,
                initialdir=str(initial_dir),
                filetypes=file_types,
            )
            return list(paths)
        else:
            path = filedialog.askopenfilename(
                parent=root,
                title=title,
                initialdir=str(initial_dir),
                filetypes=file_types,
            )
            return path
    finally:
        try:
            root.destroy()
        except Exception:
            pass

def ask_dir(dir_suffix: str = None):
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    from tkinter import Tk
    from tkinter.filedialog import askdirectory
    import os

    try:
        root = Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        root.update()
        if dir_suffix is None:
            initial_dir = os.path.abspath("./")
        else:
            initial_dir = PROJECT_ROOT / dir_suffix
        folder = askdirectory(
            title="Select a folder containing the files",
            initialdir=str(initial_dir)
        )
    finally:
        try:
            root.destroy()
        except Exception:
            pass
    return folder