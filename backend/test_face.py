import insightface

model = insightface.app.FaceAnalysis()
model.prepare(ctx_id=0)

print("ArcFace working ✅")