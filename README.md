# Purple Agent: Sentiment Analysis

An AI agent that analyzes public sentiment about any topic by searching the web and aggregating results from multiple sources.

## How It Works

### 1. Search Query Generation

- Receives a topic (e.g., "iPhone 16")
- Uses Groq LLM to generate 3 diverse search queries:
  - General reviews/opinions
  - Positive feedback
  - Criticisms/concerns

### 2. Web Search

- Executes searches using Tavily API
- Retrieves up to 5 high-quality web sources
- Deduplicates results by URL

### 3. Sentiment Analysis

- Analyzes each source using Groq LLM
- Classifies sentiment as: positive, negative, neutral, or mixed
- Extracts confidence score and supporting quote
- Uses retry logic for reliability

### 4. Aggregation

- Applies weighted consensus algorithm
- Detects controversial topics (divided opinions)
- Calculates sentiment distribution

### 5. Report Generation

- Creates comprehensive sentiment report
- Includes overall sentiment, confidence, and breakdown
- Generates natural language summary

## Technology Stack

- **LLM**: Groq API (llama-3.3-70b-versatile) - FREE tier
- **Search**: Tavily API - FREE tier (1000 searches/month)
- **Protocol**: A2A (Agent-to-Agent) for interoperability
- **Language**: Python 3.13+

## Input/Output

**Input:**

```
Analyze sentiment for: iPhone 16
```

**Output:**

```json
{
  "sentiment": "positive",
  "confidence": 0.85,
  "sources_analyzed": 5,
  "topic": "iPhone 16",
  "summary": "Public sentiment about iPhone 16 is predominantly positive...",
  "breakdown": {
    "positive": 4,
    "negative": 0,
    "neutral": 1,
    "mixed": 0
  }
}
```

## Features

- **Robust Error Handling**: Retry logic, fallback mechanisms
- **Controversy Detection**: Identifies polarizing topics
- **Caching**: Reduces redundant API calls
- **Source Quality**: Prioritizes authoritative sources
- **A2A Compatible**: Works with AgentBeats platform

## API Keys Required

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Get free keys:

- Groq: https://console.groq.com
- Tavily: https://tavily.com

## Running Locally

```bash
# Install dependencies
uv sync

# Set API keys
cp .env.example .env
# Edit .env with your keys

# Run server
uv run python server.py --host 127.0.0.1 --port 8000
```

## Docker

```bash
docker build --platform linux/amd64 -t purple-sentiment:v1 .
docker run -p 8000:8000 -e GROQ_API_KEY=xxx -e TAVILY_API_KEY=xxx purple-sentiment:v1
```

## Testing

```bash
# Run tests
uv run pytest test_agent.py --agent-url http://localhost:8000

# Test with custom topic
curl -X POST http://localhost:8000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{"role":"user","parts":[{"kind":"text","text":"Analyze sentiment for: electric vehicles"}]}'
```

## Limitations

- Free API tier limits: ~100 topics/day
- Groq rate limits: may need to add delays for high volume
- English language sources only
- Recent topics perform better (more online coverage)

## Architecture

```
User → A2A Server → Agent.run()
                      ↓
                SentimentAgent.analyze_topic()
                      ↓
        ┌─────────────┴─────────────┐
        ↓                           ↓
  Query Generation              Web Search
  (Groq LLM)                    (Tavily)
        ↓                           ↓
        └─────────────┬─────────────┘
                      ↓
            Sentiment Analysis
            (Groq LLM per source)
                      ↓
              Aggregation
              (Weighted consensus)
                      ↓
            Report Generation
                      ↓
            A2A Response (JSON)
```

## Cost

**100% FREE** when using:

- Groq free tier: 14,400 requests/day
- Tavily free tier: 1,000 searches/month

Typical cost per topic analysis: **$0.00**

---

Built for AgentBeats competition - evaluating AI sentiment analysis capabilities.
