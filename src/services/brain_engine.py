import os
import re
import datetime
from groq import Groq
# pyrefly: ignore [missing-import]
from langchain.text_splitter import RecursiveCharacterTextSplitter

class BrainEngine:
    def __init__(self):
        # 1000 tokens/chars with 200 overlap as per PRD
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = "llama-3.1-8b-instant"
    
    def _extract_temporal_filters(self, query: str):
        """
        Extract date filters from natural language queries.
        Returns (date_from, date_to) as ISO strings or (None, None).
        """
        query_lower = query.lower()
        now = datetime.datetime.now(datetime.timezone.utc)
        
        if "yesterday" in query_lower:
            yesterday = now - datetime.timedelta(days=1)
            date_from = yesterday.replace(hour=0, minute=0, second=0).isoformat()
            date_to = yesterday.replace(hour=23, minute=59, second=59).isoformat()
            return date_from, date_to
        
        if "today" in query_lower:
            date_from = now.replace(hour=0, minute=0, second=0).isoformat()
            date_to = now.isoformat()
            return date_from, date_to
        
        if "last week" in query_lower or "past week" in query_lower:
            week_ago = now - datetime.timedelta(days=7)
            date_from = week_ago.replace(hour=0, minute=0, second=0).isoformat()
            date_to = now.isoformat()
            return date_from, date_to
        
        # Match "last N days"
        match = re.search(r'last\s+(\d+)\s+days?', query_lower)
        if match:
            days = int(match.group(1))
            date_from = (now - datetime.timedelta(days=days)).replace(hour=0, minute=0, second=0).isoformat()
            date_to = now.isoformat()
            return date_from, date_to
        
        return None, None
        
    def generate_chat_response(self, text: str) -> str:
        from src.db.chroma_store import vector_db
        
        # Extract temporal intent from the query
        date_from, date_to = self._extract_temporal_filters(text)
        
        # Hybrid search: vector similarity + metadata filters
        try:
            results = vector_db.hybrid_search(
                query=text, 
                n_results=5,
                date_from=date_from,
                date_to=date_to
            )
            context = "\n".join(results.get('documents', [[]])[0])
        except Exception:
            context = "No context available."
            
        prompt = f"""You are MAGNeural, an AI Brain assistant connected to a developer's workspace.
Use the following retrieved memories (context) to inform your response. If the context doesn't contain the answer, just do your best.

--- RETRIEVED CONTEXT ---
{context}
-------------------------

User Query: {text}
Respond concisely and helpfully."""
        try:
            chat_completion = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"Groq API Error: {e}"
            
    def evaluate_chunk(self, chunk: str) -> dict:
        prompt = f"""
You are a cognitive gatekeeper for an AI Brain system. 
Analyze the following telemetry chunk from a developer's workspace.
Classify it as either 'Transient' (routine fixes, typos, basic debugging) or 'Structural' (architecture changes, DB schemas, strategic logic pivots).
Also provide a high-level `semantic_module` name that best categorizes this code (e.g., "Authentication", "Database", "Frontend UI", "Routing", "Data Processing", "API"). Keep the module name short (1-3 words).
Respond ONLY with a JSON object: {{"classification": "Transient" or "Structural", "semantic_module": "Module Name", "reason": "brief reason"}}

Chunk:
{chunk}
"""
        try:
            chat_completion = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                response_format={"type": "json_object"}
            )
            reply = chat_completion.choices[0].message.content
            import json
            parsed = json.loads(reply)
            
            if "Structural" in parsed.get("classification", ""):
                return {"classification": "Structural", "semantic_module": parsed.get("semantic_module", "Uncategorized"), "raw": reply}
            return {"classification": "Transient", "raw": reply}
        except Exception as e:
            # Fallback for POC if API fails
            print("Groq evaluation error:", e)
            return {"classification": "Structural", "semantic_module": "Uncategorized", "mock": True}

    def process_telemetry(self, raw_text: str, source: str):
        chunks = self.splitter.split_text(raw_text)
        structural_insights = []
        
        for i, chunk in enumerate(chunks):
            evaluation = self.evaluate_chunk(chunk)
            if evaluation["classification"] == "Structural":
                structural_insights.append({
                    "id": f"{source}_{i}",
                    "content": chunk,
                    "metadata": {
                        "source": source, 
                        "type": "structural_insight",
                        "module": evaluation.get("semantic_module", "Uncategorized")
                    }
                })
        return structural_insights

brain_engine = BrainEngine()
