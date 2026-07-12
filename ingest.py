from langchain_community.document_loaders import DirectoryLoader , TextLoader

Repo_path="data/repo"

def load_repo():
    documents =[]
    files=["**/*.py", "**/*.md", "**/*.txt"]

    for i in files:
        loader = DirectoryLoader(
            path=Repo_path,
            glob=i,
            loader_cls=TextLoader,
            recursive=True,
            show_progress=True,
            use_multithreading=True
        )
        documents.extend(loader.load())
    
    return documents

if __name__ == "__main__":

    docs = load_repo()

    print(f"\nTotal Documents Loaded: {len(docs)}\n")

    if docs:
        print("First Document Metadata")
        print("-" * 40)
        print(docs[0].metadata)

        print("\nFirst 500 Characters")
        print("-" * 40)
        print(docs[0].page_content[:500])