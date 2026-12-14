
from config import DATA_DIR, CHROMA_DIR, TRACE_DIR, TOP_K

def main():
    print("=" * 50)
    print("ENTERPRISE RAG ASSISTANT")
    print("=" * 50)

    print("Project configuration loaded successfully!")
    print("Data directory:", DATA_DIR)
    print("Chroma directory:", CHROMA_DIR)
    print("Trace directory:", TRACE_DIR)
    print("Top K:", TOP_K)

    print("\nLocal development mode enabled.")
    print("OpenAI generation will be enabled later.")

if __name__ == "__main__":
    main()
