from xgboost import XGBClassifier
import yaml
import pandas as pd
from pathlib import Path
from typing import Union,Literal
from pydantic import BaseModel,Field
from sklearn.linear_model import LogisticRegression
from mlflow import MlflowClient
import mlflow
from sklearn.metrics import f1_score,accuracy_score

class XGBoost(BaseModel):
    name:Literal["xgboost"]
    def build(self,params):
        return XGBClassifier(**params)
    def __str__(self):
        return self.name

class LogisticRegression(BaseModel):
    name:Literal["logistic"]
    def build(self,params):
        return LogisticRegression()
    def __str__(self):
        return self.name

class Model(BaseModel):
    model:Union[XGBoost,LogisticRegression] =  Field(...,discriminator="name")



def track_model(model,metrics,params,uri,experiment_name = "token-soct-optimizer"):
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        model_info = mlflow.xgboost.log_model(model,artifact_path=experiment_name+"-xgboost")
        mv = mlflow.register_model(model_info.model_uri,name="xgboost")
    client =  MlflowClient()
    client.set_registered_model_alias(name="xgboost",alias="current",version=mv.version)
    

def preprocess(path,region,bucket,dest = "data/"):
    data = load_data(path,region,bucket,dest)
    y = data.pop("target")
    return (data,y)

def test(path,region,bucket,model,dest = "data/"):
    data = load_data(path,region,bucket,dest)
    y = data.pop("target")
    predicted =  model.predict(data)
    return {"f1":f1_score(y,predicted),"accuracy":accuracy_score(y,predicted)}


def load_data(path,region,bucket,dest = "data/"):
    # client =  boto3.client("s3",region_name=region)
    # file_name =  dest+path.split("/")[-1]
    # try:
    #     client.download_file(bucket,path,file_name)
    #     return pd.read_parquet(file_name)
    # except Exception as e:
    #     raise e
    return pd.read_parquet(path)
    



def main():
    with open("model/data_config.yaml","r") as file:
        data_config = yaml.safe_load(file)
   
    x,y = preprocess(path = data_config["train_file_key"],region = data_config["region"],bucket=data_config["bucket"])
    with open("model/config.yaml","r") as file:
        config = yaml.safe_load(file)
    try:
        model = Model.model_validate({"model":{"name":config["name"]}}).model.build(config["params"])
        model.fit(x,y)
        metrics =  test(path = data_config["test_file_key"],region = data_config["region"],bucket=data_config["bucket"],model =  model)
        track_model(model,metrics,config["params"],data_config["tracking_uri"])
    except Exception as e:
        raise e




if __name__ == "__main__":
    main()