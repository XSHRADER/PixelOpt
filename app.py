"""PixelOpt -- Streamlit entry point.

This file is only the frame: page config and top navigation. Each tool lives in its own page under app_pages/, and anything
the pages share lives in app_shared.py and ui_components.py.

    streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="PixelOpt",
    layout="wide",
)

page = st.navigation(
    [
        st.Page("app_pages/optimize.py", title="Optimize", default=True),
        st.Page("app_pages/form_photo.py", title="Form photo"),
        st.Page("app_pages/batch.py", title="Batch"),
        st.Page("app_pages/objects.py", title="Objects"),
    ],
    position="top",
)

page.run()
