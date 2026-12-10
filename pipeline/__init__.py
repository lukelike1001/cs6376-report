"""
pipeline — shared infrastructure for the compositional verification pipeline.

    symbolic/nuxmv/run_nuxmv_verification.py   nuXmv subprocess runner + verdict parser
    resolve_pipeline_paths.py                  peak-memory (RSS) helpers
    write_pipeline_report.py                   JSON report writer + console summary

Example scripts put the repository root on sys.path and then import, e.g.:

    from pipeline.symbolic.nuxmv.run_nuxmv_verification import run_nuxmv
    from pipeline.write_pipeline_report                import write_report
"""
