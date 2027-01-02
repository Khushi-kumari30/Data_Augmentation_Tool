# Run the project in VS Code

Needs: Python 3.11 to 3.13, VS Code, and the "Python" extension by Microsoft.

1. Unzip, then in VS Code: File > Open Folder > Data_Augmentation_Tool-main
2. Terminal > New Terminal
3. Create the environment (once):
   - Windows:      py -m venv .venv
   - macOS/Linux:  python3 -m venv .venv
4. Install libraries (once, takes a few minutes):
   - Windows:      .venv\Scripts\python -m pip install -r backend\requirements.txt
   - macOS/Linux:  .venv/bin/python -m pip install -r backend/requirements.txt
5. Start the app:
   - Windows:      .venv\Scripts\python -m uvicorn main:app --app-dir backend --port 8000
   - macOS/Linux:  .venv/bin/python -m uvicorn main:app --app-dir backend --port 8000
6. Open http://localhost:8000 in a browser. Stop the server with Ctrl+C.

## Input files
- Image / Audio: a ZIP with one folder per class (cats/..., dogs/...), or one file.
- Tabular: CSV or Excel with a header row.
- Upload limit: 25 MB.

## Problems
- "py" not recognized: reinstall Python and tick "Add python.exe to PATH", or use "python".
- "No module named ...": repeat step 4 using the same .venv.
- Port already in use: close the other server, or use --port 8001 and open that port.
- Old page still showing: press Ctrl+F5.
- "This dataset is no longer available": the server restarted. Upload the file again.
