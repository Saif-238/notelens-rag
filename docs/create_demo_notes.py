from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit
root=Path(__file__).resolve().parents[1]/"notes"
pdfs={
"ml_study_notes.pdf":[
("Evaluation and splits",[
"The training set estimates model parameters. Validation compares hyperparameters, thresholds and candidate models. Reserve the test set for the final unbiased evaluation; never tune a model against the test results.",
"Stratified splitting preserves class proportions in each split. For imbalanced classification, report macro F1 and accuracy. Macro F1 calculates the F1-score for each class and averages them with equal weight.",
"Data leakage occurs when information unavailable at inference enters training. Fit scalers, imputation and PCA only on training data; transform validation and test data with those fitted objects."]),
("Training diagnostics",[
"Overfitting appears when training performance improves but validation performance worsens. Early stopping, regularization, augmentation and simpler models are common remedies.",
"Underfitting means the model performs poorly even on training examples. Increase useful model capacity, improve features or train longer when justified.",
"A confusion matrix compares true labels with predicted labels. Rows represent actual labels and columns represent predictions in the convention used by scikit-learn. Recall is true positives divided by all actual positives. Precision is true positives divided by all predicted positives."])],
"rag_study_notes.pdf":[
("RAG foundations",[
"Retrieval-augmented generation separates retrieval from answer generation. An index finds relevant text chunks from a permitted document collection, and a language model uses the retrieved context to produce a response.",
"Chunking divides large documents into manageable passages. Sentence boundaries and page numbers help preserve references. Overlapping chunks can retain context across a split.",
"Citations should point to the original document and page, not merely a generated summary. An answer unsupported by retrieved passages should be rejected or marked unverified."]),
("Retrieval and evaluation",[
"TF-IDF assigns bigger weights to words that are frequent in one document but uncommon in the collection. Cosine similarity compares vector direction to rank passages for a query.",
"Recall at k measures whether a relevant source appears among the top k retrieved items. Mean reciprocal rank averages the reciprocal of the first relevant item's rank.",
"Retrieval quality and answer quality are different. Test both, including questions that cannot be answered from the corpus. Access controls must be applied before retrieval."])],
"backend_study_notes.pdf":[
("HTTP and API design",[
"HTTP GET reads a resource and should not change server state. POST submits data to create a resource or trigger an operation. DELETE requests removal of a resource.",
"HTTP status 200 indicates success, 201 indicates creation, 400 indicates a bad request, 401 indicates missing or invalid authentication, and 403 indicates a forbidden action.",
"Authentication verifies identity. Authorization checks what an authenticated identity is permitted to do. Avoid returning sensitive internal errors or tokens to the client."]),
("Software architecture",[
"A modular monolith is a single deployable application with distinct internal modules. It reduces deployment complexity for small teams. Microservices split a system into separately deployable services but introduce network and operational complexity.",
"The C4 model describes system context, containers, components and code diagrams. A container diagram shows running applications and data stores plus their relationships.",
"An API contract specifies inputs, outputs, data types and error behavior so that components can integrate consistently. Version APIs when making incompatible changes."])]
}
for name,pages in pdfs.items():
 c=canvas.Canvas(str(root/name),pagesize=A4); w,h=A4
 for i,(title,paragraphs) in enumerate(pages,1):
  c.setFillColorRGB(.07,.19,.30); c.rect(0,h-112,w,112,fill=1,stroke=0)
  c.setFillColorRGB(1,1,1); c.setFont('Helvetica-Bold',24); c.drawString(42,h-55,title)
  c.setFont('Helvetica',10); c.drawString(42,h-82,"ILLUSTRATIVE STUDY NOTES / ORIGINAL DEMO CONTENT")
  y=h-155
  for p in paragraphs:
   c.setFillColorRGB(.08,.12,.17); c.setFont('Helvetica',13)
   for line in simpleSplit(p,'Helvetica',13,w-84): c.drawString(42,y,line); y-=19
   y-=25
  c.setFont('Helvetica',10); c.drawString(42,35,"Personal Notes RAG | Fictional learning corpus"); c.drawRightString(w-42,35,f"Page {i}"); c.showPage()
 c.save()
