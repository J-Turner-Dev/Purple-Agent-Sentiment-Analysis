from a2a.server.tasks import TaskUpdater
from a2a.types import Message, TaskState, Part, DataPart
from a2a.utils import get_message_text, new_agent_text_message
from messenger import Messenger
from purple_agent import SentimentAgent


class Agent:
    def __init__(self):
        self.messenger = Messenger()
        self.sentiment_agent = SentimentAgent()

    async def run(self, message: Message, updater: TaskUpdater) -> None:
        input_text = get_message_text(message)
        topic = self._extract_topic(input_text)

        await updater.update_status(
            TaskState.working,
            new_agent_text_message(f"Analyzing sentiment for: {topic}"),
        )

        try:
            report = self.sentiment_agent.analyze_topic(topic)

            result = {
                "sentiment": report.overall_sentiment,
                "confidence": report.confidence,
                "sources_analyzed": report.sources_analyzed,
                "topic": report.topic,
                "summary": report.summary,
                "breakdown": {
                    "positive": report.positive_count,
                    "negative": report.negative_count,
                    "neutral": report.neutral_count,
                    "mixed": report.mixed_count,
                },
            }

            await updater.add_artifact(
                parts=[Part(root=DataPart(data=result))],
                name="sentiment_analysis_result",
            )

        except Exception as e:
            await updater.update_status(
                TaskState.failed, new_agent_text_message(f"Error: {str(e)}")
            )
            raise

    def _extract_topic(self, text: str) -> str:
        if ":" in text:
            return text.split(":", 1)[1].strip()
        return text.strip()
