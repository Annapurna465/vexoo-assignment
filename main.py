# ==============================
# VEXOO LABS AI ENGINEER ASSIGNMENT
# ==============================

# -------- IMPORTS -------- #
from datasets import load_dataset


# ==============================
# PART 1: DOCUMENT INGESTION
# ==============================

class DocumentProcessor:
    def __init__(self, window_size=2000, overlap=500):
        self.window_size = window_size
        self.overlap = overlap

    def sliding_window(self, text):
        """Split text into overlapping chunks"""
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.window_size
            chunks.append(text[start:end])
            start += (self.window_size - self.overlap)

        return chunks


class KnowledgePyramid:
    def summarize(self, text):
        """Generate simple summary (placeholder)"""
        return text[:150]

    def categorize(self, text):
        """Assign category based on keywords"""
        text_lower = text.lower()

        if "ai" in text_lower:
            return "Technology"
        elif "finance" in text_lower:
            return "Finance"
        elif "health" in text_lower:
            return "Healthcare"
        else:
            return "General"

    def extract_keywords(self, text):
        """Extract simple keywords"""
        words = text.split()
        return list(set(words[:10]))

    def build(self, chunks):
        """Build knowledge pyramid for each chunk"""
        pyramid = []

        for chunk in chunks:
            pyramid.append({
                "raw_text": chunk,
                "summary": self.summarize(chunk),
                "category": self.categorize(chunk),
                "keywords": self.extract_keywords(chunk)
            })

        return pyramid


# ==============================
# PART 1: RETRIEVAL SYSTEM
# ==============================

class Retriever:
    def similarity(self, query, text):
        """Simple word overlap similarity"""
        return len(set(query.lower().split()) & set(text.lower().split()))

    def search(self, query, pyramid):
        """Find best matching content"""
        best_score = 0
        best_result = "No relevant result found."

        for item in pyramid:
            for value in item.values():
                if isinstance(value, list):
                    value = " ".join(value)

                score = self.similarity(query, value)

                if score > best_score:
                    best_score = score
                    best_result = value

        return best_result


# ==============================
# PART 2: GSM8K TRAINING
# ==============================

class GSM8KTrainer:
    def __init__(self):
        self.dataset = None

    def load_data(self):
        """Load GSM8K dataset"""
        print("Loading dataset...")
        self.dataset = load_dataset("gsm8k", "main")

    def prepare_data(self):
        """Split dataset"""
        self.train_data = self.dataset['train'].select(range(3000))
        self.test_data = self.dataset['test'].select(range(1000))

    def train(self):
        """Simulated training loop"""
        print("Training started...")

        for i, _ in enumerate(self.train_data):
            if i % 500 == 0:
                print(f"Training step {i}")

        print("Training completed!")

    def evaluate(self):
        """Evaluate model performance"""
        correct = 0

        for sample in self.test_data:
            prediction = "dummy answer"
            if prediction == sample["answer"]:
                correct += 1

        accuracy = correct / len(self.test_data)
        print(f"Evaluation Accuracy: {accuracy}")


# ==============================
# BONUS: ROUTING SYSTEM
# ==============================

class QueryRouter:
    def route(self, query):
        """Route query to appropriate module"""
        query = query.lower()

        if any(word in query for word in ["calculate", "sum", "math"]):
            return "Math Module"
        elif "law" in query:
            return "Legal Module"
        else:
            return "General Module"


# ==============================
# MAIN EXECUTION
# ==============================

def main():
    # Sample document
    text = """Artificial Intelligence is transforming industries. 
    Data science is growing rapidly. AI is widely used in healthcare, 
    finance, automation, and more."""

    # Step 1: Process document
    processor = DocumentProcessor()
    chunks = processor.sliding_window(text)

    pyramid_builder = KnowledgePyramid()
    pyramid = pyramid_builder.build(chunks)

    # Step 2: Query input
    query = input("Enter your query: ")

    # Step 3: Route query
    router = QueryRouter()
    route = router.route(query)
    print(f"Routed to: {route}")

    # Step 4: Retrieve answer
    retriever = Retriever()
    result = retriever.search(query, pyramid)
    print(f"Answer: {result}")

    # Step 5: Train model
    trainer = GSM8KTrainer()
    trainer.load_data()
    trainer.prepare_data()
    trainer.train()
    trainer.evaluate()


if __name__ == "__main__":
    main()