#!/usr/bin/env python3

import rclpy

from controllers.quality_feedback import (
    QualityFeedback,
)


def main():

    rclpy.init()

    node = QualityFeedback(
        target=0.65
    )

    print(
        "Waiting for /lar_iqa/score..."
    )

    try:

        while rclpy.ok():

            rclpy.spin_once(
                node,
                timeout_sec=1.0,
            )

            if not node.available():
                print("No quality yet")
                continue

            print(
                f"Q={node.quality:.4f} | "
                f"target={node.target:.2f} | "
                f"error={node.error():+.4f} | "
                f"age={node.age_s():.2f}s | "
                f"{'GOOD' if node.good() else 'LOW'}"
            )

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
