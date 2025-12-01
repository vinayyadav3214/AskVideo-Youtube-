import os
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

def build_index(video_id):

    # Step 1 — Fetch transcript (NEW API FIX)
    try:
        fetched_transcript = YouTubeTranscriptApi().fetch(video_id, languages=['en'])
        transcript_list = fetched_transcript.to_raw_data()
        transcript = " ".join(chunk["text"] for chunk in transcript_list)
        print(transcript)
    
    except TranscriptsDisabled:
        raise Exception("Captions are disabled for this video.")
    except NoTranscriptFound:
        raise Exception("No transcript available for this video.")
    except Exception as e:
        raise Exception(f"Error fetching transcript: {e}")

    # Step 2 — Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    # Step 3 — Embeddings + Vector Store
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Step 4 — Retriever
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    # Step 5 — Prompt + LLM
    os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
    llm = ChatGroq(model="llama-3.1-8b-instant")

    prompt = PromptTemplate(
        template="""
        You are a helpful assistant.
        Answer ONLY using the transcript context below.
        If the context does not contain the answer, say you don't know.

        {context}
        Question: {question}
        """,
        input_variables=["context", "question"]
    )

    def format_docs(retrieved_docs):
        return "\n\n".join(doc.page_content for doc in retrieved_docs)

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    })

    parser = StrOutputParser()

    main_chain = parallel_chain | prompt | llm | parser

    return vector_store, retriever, main_chain
