import streamlit as st


def main():
    st.set_page_config(page_title="ML-M2 Preview", layout="centered")

    st.title("ML-M2 - Preview Space")
    st.caption("Interactive demos: Pokemon (regressor) · Sonar (batch classifier)")

    st.write("Open the Pages menu (top-left) to choose Pokemon or Sonar.")
    st.markdown("- Pokemon: interactive regressor\n- Sonar: batch classifier (CSV upload)")
    st.info("Successful preview deploys auto-promote to the main Space automatically.")


if __name__ == "__main__":
    main()
