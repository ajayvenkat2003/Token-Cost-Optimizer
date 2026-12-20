from fastapi import FastAPI
import yaml
import mlflow
from sentence_transformers import SentenceTransformer
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse,FileResponse
from pydantic import BaseModel 
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_mongodb.retrievers import MongoDBAtlasHybridSearchRetriever
from langchain_core.prompts import ChatPromptTemplate
from pymongo import MongoClient
import os
#os.environ["GROQ_API_KEY"] = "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"

with open("server/server_config.yaml","r") as file:
    config = yaml.safe_load(file)
mlflow.set_tracking_uri(config["uri"])
model = mlflow.xgboost.load_model("models:/"+config["model"]+"@current")
embed = mlflow.sentence_transformers.load_model("models:/"+config["transformer"]+"@current")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=1.0,
    top_p=1.0,
    max_tokens=1024,
    reasoning_effort="medium"
)
slm =  ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=1.0,
    top_p=1.0,
    max_tokens=1000,
    reasoning_effort="low"
)

client =  MongoClient("mongodb+srv://ajayvenkat1542003_db_user:J6elPxoZ2fGsLuXE@cluster1.exxdsnm.mongodb.net/")
collection = client["rag"]["no_dup_docs"]
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectordb =  MongoDBAtlasVectorSearch(embedding=embeddings,collection=collection,index_name="vector_index")
retriever = vectordb.as_retriever(kwargs={"k":5})
hybrid =  MongoDBAtlasHybridSearchRetriever(vectorstore=vectordb,
                                            search_index_name="search_index",
                                            top_k=3,
                                            vector_penalty=30,fulltext_penalty=50) 

prompt_template = ChatPromptTemplate.from_template("You are a medical assistant. Answer the user's question concisely using your own medical knowledge. Use the provided context only if it is relevant to the question. Ignore irrelevant context.Output only direct answer. \n context:[{context}]\n question:{question}")

app =  FastAPI()
templates =  Jinja2Templates(directory="server/static")

def getContext(question):
    docs = hybrid.invoke(question)
    return "\n\n".join([f"{d.page_content}" for d in docs])

@app.get("/",response_class=HTMLResponse)
def home():
    return FileResponse(
        "server/static/index.html"
    )

@app.get("/health")
def health():
    return {"status":"ok"}

class InferenceBody(BaseModel):
    query:str
    top_k:int
    model_tier:str

@app.post("/online")
def onlineInference(req:InferenceBody):
    try:
        context = getContext(req.query)
        prompt = prompt_template.invoke({"context":context,"question":req.query}).messages[0].content
        label = model.predict(embed.encode(req.query).reshape(1,-1))[0]
        if label==0:
            response = slm.invoke(prompt)
        else:
            response = llm.invoke(prompt)
        return response.content
    except Exception as e:
        return e

