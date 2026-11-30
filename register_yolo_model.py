import mlflow
import mlflow.pyfunc
from ultralytics import YOLO

class F1YOLOModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params=None):
        results = []
        for image_path in model_input["image_path"]:
            prediction = self.model.predict(image_path, verbose=False)
            results.append(prediction[0].tojson())
        return results

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("f1-video-analytics")

with mlflow.start_run(run_name="f1-yolo-model-registration"):
    mlflow.pyfunc.log_model(
        artifact_path="f1_yolo_model",
        python_model=F1YOLOModel(),
        artifacts={"weights": "weights/f1-four-team-best.pt"},
        registered_model_name="f1-team-detector",
        pip_requirements=["mlflow", "ultralytics", "pandas"]
    )