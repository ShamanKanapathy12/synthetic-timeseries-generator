import streamlit as st

class PageStyleConfig:
    def __init__(self):
        self.set_page_config()

    def set_page_config(self):
        st.set_page_config(
            page_title="Synthetic Data Generation",
            page_icon=":robot_face:",
            layout="wide",
            initial_sidebar_state="auto",
        )