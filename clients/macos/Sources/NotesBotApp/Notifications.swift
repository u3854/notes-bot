import Foundation
import UserNotifications
import os

/// Sends native macOS notifications when launched as a `.app` bundle; safe no-op under `swift run`.
@MainActor
final class NotificationManager: NSObject, UNUserNotificationCenterDelegate {
    static let shared = NotificationManager()

    private let logger = Logger(subsystem: "local.notesbot.macos", category: "notifications")

    private let isBundledApp: Bool = {
        Bundle.main.bundleURL.pathExtension == "app" && Bundle.main.bundleIdentifier != nil
    }()

    private var requestedAuth = false
    private var delegateInstalled = false

    private override init() {
        super.init()
    }

    private func ensureDelegate() {
        guard isBundledApp, !delegateInstalled else { return }
        delegateInstalled = true
        UNUserNotificationCenter.current().delegate = self
    }

    func requestAuthorizationIfAvailable() {
        guard isBundledApp else { return }
        ensureDelegate()
        guard !requestedAuth else { return }
        requestedAuth = true
        UNUserNotificationCenter.current().requestAuthorization(
            options: [.alert, .sound, .badge]
        ) { [logger] granted, error in
            if let error {
                logger.error("Notification authorization error: \(error.localizedDescription, privacy: .public)")
            } else {
                logger.info("Notification authorization granted=\(granted, privacy: .public)")
            }
        }
    }

    func postPromptNotification(for prompt: PendingPromptRecord) {
        guard isBundledApp else { return }
        ensureDelegate()
        requestAuthorizationIfAvailable()

        let content = UNMutableNotificationContent()
        switch prompt.kind {
        case "reminder_due":
            content.title = "Reminder"
        case "confirm_event_closure":
            content.title = "Event Check-in"
        case "confirm_action":
            content.title = "Confirmation Needed"
        default:
            content.title = "Notes Bot"
        }
        content.body = prompt.message
        content.sound = .default

        let req = UNNotificationRequest(
            identifier: "notesbot-\(prompt.id)",
            content: content,
            trigger: nil
        )
        UNUserNotificationCenter.current().add(req) { [logger] error in
            if let error {
                logger.error("Failed to schedule notification \(prompt.id, privacy: .public): \(error.localizedDescription, privacy: .public)")
            } else {
                logger.info("Posted notification for prompt \(prompt.id, privacy: .public)")
            }
        }
    }

    nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification,
        withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void
    ) {
        completionHandler([.banner, .sound, .list])
    }
}
