import requests
import numpy as np


class BackendClient:

    def __init__(self,
                 url="http://127.0.0.1:5000/secure_verify"):

        self.url = url

    def verify(self, embedding):

        if embedding is None:

            return {
                "success": False,
                "msg": "No Embedding"
            }

        payload = {

            "embedding": embedding.astype(
                np.float32
            ).tolist()

        }

        try:

            response = requests.post(

                self.url,

                json=payload,

                timeout=5

            )

            if response.status_code != 200:

                return {

                    "success": False,

                    "msg": "Server Error"

                }

            return response.json()

        except Exception as e:

            return {

                "success": False,

                "msg": str(e)

            }