
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from colorama import Fore, Style, init
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()
init(autoreset=True)

template = "Anser the question using only the context.\n\nContext: {context}\n\nQuestion: {question}"
prompt=ChatPromptTemplate.from_template(template)


# NO API KEY ANYWHERE
print(Fore.GREEN + Style.BRIGHT + "Running 100% offline — no API key!" + Style.RESET_ALL)

# 1. Local LLM (Ollama)
llm = OllamaLLM(model="llama3.2")  # or mistral, phi3, gemma2

# 2. Local embeddings (Hugging Face)
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"  # downloads once, then offline
)

# 3. Local vector DB (FAISS)
vectorstore = FAISS.from_texts(
    ["Adam goes to at XYZ School", "Richard is his friend"],
    embedding=embeddings
)

# 4. Retrieval
query = "what is Adam's friend?"
docs = vectorstore.similarity_search(query, k=1)
#print(Fore.CYAN + f"Retrieved: {docs[0].page_content}" + Style.RESET_ALL)

# 5. RAG Chain
# prompt = ChatPromptTemplate.from_template(
#     "Answer using only the context:\n\nContext: {context}\n\nQuestion: {question}"
# )
# chain = prompt | llm | StrOutputParser()

# answer = chain.invoke({
#     "context": docs[0].page_content,
#     "question": query
# })

# print(Fore.BLUE + f"A: {answer}" + Style.RESET_ALL)

# 6. Quering as a retriever
retriever = vectorstore.as_retriever()
retriver_chain ={
    "context": retriever,
    "question": RunnablePassthrough(),
} | prompt | llm | StrOutputParser()


response = retriver_chain.invoke(query)
print(Fore.GREEN + f"A: {response}" + Style.RESET_ALL)


