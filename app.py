import streamlit as st
from core import get_pdf_text, get_text_chunks, get_vector_store, get_conversational_chain

def user_input(user_question):
    """
    Handles user input and generates a response from the AI.
    """
    if st.session_state.vector_store:
        docs = st.session_state.vector_store.similarity_search(user_question)
        chain = get_conversational_chain()
        response = chain(
            {"input_documents": docs, "question": user_question},
            return_only_outputs=True
        )
        st.write("Reply: ", response["output_text"])
    else:
        st.write("Please process your documents first.")

def main():
    # Set up the main page configuration
    st.set_page_config(page_title="Chat with PDFs", page_icon="📚")
    st.header("Conversational Academic Assistant 🤖")

    # Initialize session state variables if they don't exist
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

    # User input text box
    user_question = st.text_input("Ask a question from your PDF files:")
    if user_question:
        user_input(user_question)

    # Sidebar for uploading and processing files
    with st.sidebar:
        st.subheader("Your Documents")
        pdf_docs = st.file_uploader("Upload your PDF files here", accept_multiple_files=True)
        if st.button("Process Documents"):
            if pdf_docs:
                with st.spinner("Processing..."):
                    # Step 1: Get PDF text
                    raw_text = get_pdf_text(pdf_docs)

                    # Step 2: Get text chunks
                    text_chunks = get_text_chunks(raw_text)

                    # Step 3: Create and store the vector store in session state
                    st.session_state.vector_store = get_vector_store(text_chunks)

                    st.success("Done! You can now ask questions.")
            else:
                st.warning("Please upload at least one PDF file.")

if __name__ == "__main__":
    main()