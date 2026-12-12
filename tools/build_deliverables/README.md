# Building the report, slides and other deliverables

These scripts turn the pipeline outputs (`reports/`, `models/`) into the submission files in
`deliverables/`. Every number in the report and slides is read from those outputs, so after
re-running the pipeline you can rebuild everything and the text stays consistent.
They are not needed to run the model or the demo.

Run the commands from the project folder, in this order.

| Step | Command | Needs | Output |
|---|---|---|---|
| 1 | `python scripts/run_all.py` | project venv | all pipeline outputs |
| 2 | `python tools/build_deliverables/make_whatif.py .` | project venv | `tools/build_deliverables/whatif.json` |
| 3 | `python tools/build_deliverables/make_diagram.py deliverables/assets/kdd_workflow.png` | matplotlib | KDD diagram |
| 4 | `streamlit run app/streamlit_app.py --server.headless true --server.port 8765`, then in a second terminal `python tools/build_deliverables/screenshot_app.py http://localhost:8765 deliverables/assets app/sample_customers.csv`; stop the app afterwards | playwright with Google Chrome | `deliverables/assets/app_*.png` |
| 5 | `python tools/build_deliverables/build_report.py .` | pandas, python-docx | `deliverables/Final_Report_Churn_Prediction.docx` |
| 6 | `powershell -File tools/build_deliverables/docx_to_pdf.ps1 -In <full path to .docx> -Out <full path to .pdf>` | Windows with Microsoft Word | report PDF (updates the table of contents) |
| 7 | `python tools/build_deliverables/build_slides.py .` | pandas, python-pptx | `deliverables/Churn_Retention_Slides.pptx` |
| 7b | `python tools/build_deliverables/build_proposal.py .`, then step 6 for its PDF | python-docx | `deliverables/Project_Proposal.docx` |
| 8 | `python tools/build_deliverables/make_notebook.py notebooks/KDD_walkthrough.ipynb`, then `jupyter nbconvert --to notebook --execute --inplace notebooks/KDD_walkthrough.ipynb` | project venv | executed walkthrough notebook |
| 9 | `python tools/build_deliverables/make_demo_script.py .` and `python tools/build_deliverables/fill_readme.py .` | pandas (needs `whatif.json` from step 2) | `docs/demo_video_script.md`, results section of `README.md` |

`pip install python-docx python-pptx playwright nbformat` adds the extra libraries (steps 3–9) to any
Python with pandas. Steps 5, 7 and 9 also import `src/config.py`, so run them from the project folder.
The report counts the tests with the project venv's pytest when that venv exists.

Rebuilding overwrites the DOCX and PPTX. If you have typed names, NIM or links into those
files by hand, either type them again after rebuilding or put them into the scripts:
`report_ch123.py` (cover page), `report_ch6.py` (public links) and `build_slides.py`
(title and last slide).
