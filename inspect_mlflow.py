import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")

run_id = "82c152da03dc4b7480e94f7c81664205"
client = MlflowClient()

run = client.get_run(run_id)

print("Artifact URI:", run.info.artifact_uri)
print("\nArtifacts:")

def show_artifacts(path=""):
    items = client.list_artifacts(run_id, path)
    for item in items:
        print(item.path, "directory" if item.is_dir else "file")
        if item.is_dir:
            show_artifacts(item.path)

show_artifacts()