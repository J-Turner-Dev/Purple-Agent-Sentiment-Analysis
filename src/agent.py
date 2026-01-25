from a2a.server.tasks import TaskUpdater
from a2a.types import Message, TaskState, Part, TextPart
from a2a.utils import get_message_text, new_agent_text_message
from messenger import Messenger

# Import your existing sentiment agent
from purple_agent import SentimentAgent


class Agent:
    def __init__(self):
        self.messenger = Messenger()
        self.sentiment_agent = SentimentAgent()  # Your existing agent

    async def run(self, message: Message, updater: TaskUpdater) -> None:
        """Run sentiment analysis on the given topic."""

        # Extract topic from message
        input_text = get_message_text(message)
        topic = self._extract_topic(input_text)

        # Update status: starting
        await updater.update_status(
            TaskState.working,
            new_agent_text_message(f"Analyzing sentiment for: {topic}"),
        )

        try:
            # Run your sentiment analysis
            report = self.sentiment_agent.analyze_topic(topic)

            # Format results as JSON
            result = {
                "topic": report.topic,
                "sentiment": report.overall_sentiment,
                "confidence": report.confidence,
                "sources_analyzed": report.sources_analyzed,
                "summary": report.summary,
            }

            # Return results
            import json

            await updater.add_artifact(
                parts=[Part(root=TextPart(text=json.dumps(result, indent=2)))],
                name="sentiment_analysis_result",
            )

        except Exception as e:
            # Handle errors
            await updater.update_status(
                TaskState.failed, new_agent_text_message(f"Error: {str(e)}")
            )

    def _extract_topic(self, text: str) -> str:
        """Extract topic from task text."""
        if ":" in text:
            return text.split(":", 1)[1].strip()
        return text.strip()
