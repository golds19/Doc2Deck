from qdrant_client import QdrantClient

# Test what query_points returns
client = QdrantClient(url="http://localhost:6333", timeout=30)

# Check if collection exists and has points
try:
    collection_info = client.get_collection("documents")
    print(f"Collection exists: {collection_info.config.params}")
    print(f"Points count: {collection_info.points_count}")

    # Try a simple query
    import numpy as np
    test_vector = np.random.rand(1536).tolist()

    response = client.query_points(
        collection_name="documents",
        query=test_vector,
        limit=5,
        with_payload=True
    )

    print(f"\nResponse type: {type(response)}")
    print(f"Response: {response}")
    print(f"\nHas .points attribute: {hasattr(response, 'points')}")
    if hasattr(response, 'points'):
        print(f"Points: {response.points}")

except Exception as e:
    print(f"Error: {e}")
