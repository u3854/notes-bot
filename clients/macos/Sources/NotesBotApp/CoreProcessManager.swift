import Foundation

/// Manages a local `notes-core` child process tied to the macOS app lifecycle.
/// If a `notes-core` instance is already responding on the configured URL, it is reused
/// and left running when the app quits.
@MainActor
final class CoreProcessManager {
    private var process: Process?
    private var ownsProcess = false
    private(set) var lastLogPath: String?

    var isManagingProcess: Bool {
        ownsProcess && (process?.isRunning ?? false)
    }

    /// Ensures `notes-core` is reachable on `baseURL` when it points to localhost.
    /// Returns `true` if a server is already running or was successfully spawned and became healthy.
    func ensureRunning(baseURL: URL) async -> Bool {
        if await isHealthy(baseURL: baseURL) {
            return true
        }
        guard Self.isLocalHost(baseURL) else {
            return false
        }
        if isManagingProcess {
            return await waitUntilHealthy(baseURL: baseURL, timeoutSeconds: 10)
        }
        guard let coreDir = Self.resolveCoreDirectory() else {
            return false
        }
        guard spawn(coreDir: coreDir, baseURL: baseURL) else {
            return false
        }
        return await waitUntilHealthy(baseURL: baseURL, timeoutSeconds: 15)
    }

    func stopIfOwned() {
        guard ownsProcess, let proc = process else { return }
        if proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(2.5)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
            }
        }
        process = nil
        ownsProcess = false
    }

    private func spawn(coreDir: URL, baseURL: URL) -> Bool {
        let venvBin = coreDir.appendingPathComponent(".venv/bin/notes-core")
        let fm = FileManager.default

        let proc = Process()
        if fm.isExecutableFile(atPath: venvBin.path) {
            proc.executableURL = venvBin
            proc.arguments = []
        } else {
            let uvCandidates = ["/opt/homebrew/bin/uv", "/usr/local/bin/uv", "/usr/bin/uv"]
            guard let uvPath = uvCandidates.first(where: { fm.isExecutableFile(atPath: $0) }) else {
                return false
            }
            proc.executableURL = URL(fileURLWithPath: uvPath)
            proc.arguments = ["run", "--offline", "notes-core"]
        }

        proc.currentDirectoryURL = coreDir
        var env = ProcessInfo.processInfo.environment
        if let port = baseURL.port {
            env["NOTES_BOT_PORT"] = String(port)
        }
        if let host = baseURL.host, !host.isEmpty {
            env["NOTES_BOT_HOST"] = host
        }
        proc.environment = env

        // Log stdout/stderr to file so GUI launches never deadlock on full pipes.
        let logDir = fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/notes-bot")
        try? fm.createDirectory(at: logDir, withIntermediateDirectories: true)
        let logURL = logDir.appendingPathComponent("core.log")
        if !fm.fileExists(atPath: logURL.path) {
            fm.createFile(atPath: logURL.path, contents: nil)
        }
        if let handle = try? FileHandle(forWritingTo: logURL) {
            handle.seekToEndOfFile()
            proc.standardOutput = handle
            proc.standardError = handle
            lastLogPath = logURL.path
        }

        do {
            try proc.run()
            self.process = proc
            self.ownsProcess = true
            return true
        } catch {
            return false
        }
    }

    private func waitUntilHealthy(baseURL: URL, timeoutSeconds: Double) async -> Bool {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while Date() < deadline {
            if await isHealthy(baseURL: baseURL) {
                return true
            }
            if let proc = process, !proc.isRunning {
                return false
            }
            try? await Task.sleep(for: .milliseconds(250))
        }
        return await isHealthy(baseURL: baseURL)
    }

    private func isHealthy(baseURL: URL) async -> Bool {
        let healthURL = baseURL.appendingPathComponent("api/v1/health")
        var req = URLRequest(url: healthURL)
        req.timeoutInterval = 1.5
        do {
            let (_, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse {
                return (200..<300).contains(http.statusCode)
            }
            return false
        } catch {
            return false
        }
    }

    private static func isLocalHost(_ url: URL) -> Bool {
        guard let host = url.host?.lowercased() else { return false }
        return host == "127.0.0.1" || host == "localhost" || host == "::1"
    }

    private static func resolveCoreDirectory() -> URL? {
        let fm = FileManager.default
        var candidates: [String] = []

        if let envDir = ProcessInfo.processInfo.environment["NOTES_BOT_CORE_DIR"], !envDir.isEmpty {
            candidates.append(envDir)
        }
        if let plistDir = Bundle.main.object(forInfoDictionaryKey: "NotesBotCoreDir") as? String,
           !plistDir.isEmpty {
            candidates.append(plistDir)
        }

        // Relative to clients/macos/build/NotesBot.app -> repo root/core
        let fromBundle = Bundle.main.bundleURL
            .deletingLastPathComponent() // build
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // clients
            .deletingLastPathComponent() // repo root
            .appendingPathComponent("core")
        candidates.append(fromBundle.path)

        // Relative to cwd
        candidates.append(
            URL(fileURLWithPath: fm.currentDirectoryPath).appendingPathComponent("core").path
        )

        for path in candidates {
            let pyproject = URL(fileURLWithPath: path).appendingPathComponent("pyproject.toml").path
            if fm.fileExists(atPath: pyproject) {
                return URL(fileURLWithPath: path)
            }
        }
        return nil
    }
}
