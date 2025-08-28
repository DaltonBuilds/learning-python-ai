`curl -X POST -F "file=@progit.pdf" http://localhost:9000/upload`

```curl -X POST \
  http://localhost:9000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What makes up most of the PCA exam?",
    "pdf_id": "pca-exam.pdf",
    "chat_history": []
  }'


```
