import logging

from google.cloud import pubsub_v1
from google.oauth2.service_account import Credentials

from app.config.settings import PROJECT_ID, SUBSCRIPTION_ID
from app.core.event_handler import EventHandler

logger = logging.getLogger(__name__)


class PubSubConsumer:
    def __init__(self, event_handler: EventHandler, credentials: Credentials):
        self.event_handler = event_handler
        self.subscriber = pubsub_v1.SubscriberClient(credentials=credentials)
        self.subscription_path = self.subscriber.subscription_path(
            PROJECT_ID,
            SUBSCRIPTION_ID,
        )

    def callback(self, message) -> None:
        try:
            print(message.data)
            self.event_handler.process(message.data)
            message.ack()
            logger.info("Message acknowledged successfully")

        except ValueError as exc:
            logger.error("Permanent message error: %s", exc)
            message.ack()

        except FileNotFoundError as exc:
            logger.error("YAML file not found: %s", exc)
            message.nack()

        except Exception:
            logger.exception("Unhandled error while processing message")
            message.nack()

    def start(self) -> None:
        logger.info("Starting Pub/Sub consumer on %s", self.subscription_path)

        streaming_pull_future = self.subscriber.subscribe(
            self.subscription_path,
            callback=self.callback,
        )

        logger.info("Waiting for Pub/Sub messages...")

        try:
            streaming_pull_future.result()
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received, shutting down consumer")
            streaming_pull_future.cancel()
