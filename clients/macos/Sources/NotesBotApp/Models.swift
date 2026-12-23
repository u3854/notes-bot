import Foundation

// MARK: - Generic JSON Value (Sendable + Codable)

enum JSONValue: Codable, Sendable, Hashable {
    case string(String)
    case int(Int)
    case double(Double)
    case bool(Bool)
    case array([JSONValue])
    case object([String: JSONValue])
    case null

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? container.decode(Int.self) {
            self = .int(i)
        } else if let d = try? container.decode(Double.self) {
            self = .double(d)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let a = try? container.decode([JSONValue].self) {
            self = .array(a)
        } else if let o = try? container.decode([String: JSONValue].self) {
            self = .object(o)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported JSON value"
            )
        }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let v): try container.encode(v)
        case .int(let v): try container.encode(v)
        case .double(let v): try container.encode(v)
        case .bool(let v): try container.encode(v)
        case .array(let v): try container.encode(v)
        case .object(let v): try container.encode(v)
        case .null: try container.encodeNil()
        }
    }

    var stringValue: String? {
        if case .string(let v) = self { return v }
        return nil
    }

    var boolValue: Bool? {
        if case .bool(let v) = self { return v }
        return nil
    }

    var arrayValue: [JSONValue]? {
        if case .array(let v) = self { return v }
        return nil
    }

    var objectValue: [String: JSONValue]? {
        if case .object(let v) = self { return v }
        return nil
    }

    var stringArray: [String] {
        arrayValue?.compactMap(\.stringValue) ?? []
    }
}

// MARK: - Agent Contract

struct PromptOption: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let label: String
}

struct AgentPrompt: Codable, Sendable, Hashable {
    let kind: String
    let message: String
    let options: [PromptOption]
    let payload: [String: JSONValue]

    var persistedPromptId: String? {
        payload["prompt_id"]?.stringValue
    }
}

struct OutputItem: Codable, Sendable, Identifiable, Hashable {
    let kind: String
    let pointer: String?
    let title: String
    let body: String
    let meta: [String: JSONValue]

    var id: String {
        "\(kind)|\(pointer ?? title)|\(body.prefix(24))"
    }
}

struct ToolTraceEntry: Codable, Sendable, Identifiable, Hashable {
    let agentId: String
    let tool: String
    let arguments: [String: JSONValue]
    let ok: Bool
    let action: String?
    let summary: String
    let durationMs: Int
    let inputTokens: Int?
    let outputTokens: Int?

    var id: String {
        "\(agentId)|\(tool)|\(summary)|\(durationMs)|\(inputTokens ?? -1)|\(outputTokens ?? -1)|\(arguments.count)"
    }

    enum CodingKeys: String, CodingKey {
        case tool, arguments, ok, action, summary
        case agentId = "agent_id"
        case durationMs = "duration_ms"
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
    }

    init(
        agentId: String = "main",
        tool: String,
        arguments: [String: JSONValue],
        ok: Bool,
        action: String?,
        summary: String,
        durationMs: Int,
        inputTokens: Int? = nil,
        outputTokens: Int? = nil
    ) {
        self.agentId = agentId
        self.tool = tool
        self.arguments = arguments
        self.ok = ok
        self.action = action
        self.summary = summary
        self.durationMs = durationMs
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.agentId = try c.decodeIfPresent(String.self, forKey: .agentId) ?? "main"
        self.tool = try c.decode(String.self, forKey: .tool)
        self.arguments = try c.decodeIfPresent([String: JSONValue].self, forKey: .arguments) ?? [:]
        self.ok = try c.decodeIfPresent(Bool.self, forKey: .ok) ?? true
        self.action = try c.decodeIfPresent(String.self, forKey: .action)
        self.summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        self.durationMs = try c.decodeIfPresent(Int.self, forKey: .durationMs) ?? 0
        self.inputTokens = try c.decodeIfPresent(Int.self, forKey: .inputTokens)
        self.outputTokens = try c.decodeIfPresent(Int.self, forKey: .outputTokens)
    }
}

struct AgentResponse: Codable, Sendable, Hashable {
    let response: String
    let prompt: AgentPrompt?
    let output: [OutputItem]
    let trace: [ToolTraceEntry]

    init(
        response: String,
        prompt: AgentPrompt?,
        output: [OutputItem],
        trace: [ToolTraceEntry] = []
    ) {
        self.response = response
        self.prompt = prompt
        self.output = output
        self.trace = trace
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.response = try c.decodeIfPresent(String.self, forKey: .response) ?? ""
        self.prompt = try c.decodeIfPresent(AgentPrompt.self, forKey: .prompt)
        self.output = try c.decodeIfPresent([OutputItem].self, forKey: .output) ?? []
        self.trace = try c.decodeIfPresent([ToolTraceEntry].self, forKey: .trace) ?? []
    }
}

// MARK: - Core Entities

struct RecurrenceRule: Codable, Sendable, Hashable {
    var freq: String
    var interval: Int
    var byweekday: [Int]?
    var until: String?

    init(freq: String = "daily", interval: Int = 1, byweekday: [Int]? = nil, until: String? = nil) {
        self.freq = freq
        self.interval = interval
        self.byweekday = byweekday
        self.until = until
    }
}

struct ShelfRecord: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let pointer: String
    let slug: String
    let name: String
    let description: String
    let createdAt: String
    let updatedAt: String
    let version: Int

    enum CodingKeys: String, CodingKey {
        case id, pointer, slug, name, description, version
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

struct BookPageRef: Codable, Sendable, Identifiable, Hashable {
    let pageId: String
    let pointer: String
    let title: String
    let shelfId: String
    let shelfSlug: String
    let isCrossShelf: Bool
    let position: Int
    let addedBy: String
    let addedAt: String

    var id: String { pageId }

    enum CodingKeys: String, CodingKey {
        case pointer, title, position
        case pageId = "page_id"
        case shelfId = "shelf_id"
        case shelfSlug = "shelf_slug"
        case isCrossShelf = "is_cross_shelf"
        case addedBy = "added_by"
        case addedAt = "added_at"
    }
}

struct BookRecord: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let pointer: String
    let shelfId: String
    let shelfSlug: String
    let slug: String
    let title: String
    let description: String
    let createdBy: String
    let pages: [BookPageRef]
    let createdAt: String
    let updatedAt: String
    let version: Int

    enum CodingKeys: String, CodingKey {
        case id, pointer, slug, title, description, pages, version
        case shelfId = "shelf_id"
        case shelfSlug = "shelf_slug"
        case createdBy = "created_by"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

struct PageRecord: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let pointer: String
    let shelfId: String
    let shelfSlug: String
    let slug: String
    let title: String
    let body: String
    let tags: [String]
    let bookPointers: [String]
    let createdAt: String
    let updatedAt: String
    let version: Int

    enum CodingKeys: String, CodingKey {
        case id, pointer, slug, title, body, tags, version
        case shelfId = "shelf_id"
        case shelfSlug = "shelf_slug"
        case bookPointers = "book_pointers"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

struct EventRecord: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let pointer: String
    let title: String
    let description: String
    let startAt: String
    let endAt: String?
    let timezone: String
    let recurrence: RecurrenceRule?
    let tags: [String]
    let shelfId: String?
    let shelfSlug: String?
    let createdAt: String
    let updatedAt: String
    let version: Int

    enum CodingKeys: String, CodingKey {
        case id, pointer, title, description, timezone, recurrence, tags, version
        case startAt = "start_at"
        case endAt = "end_at"
        case shelfId = "shelf_id"
        case shelfSlug = "shelf_slug"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

struct EventOccurrenceRecord: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let eventId: String
    let scheduledStart: String
    let status: String
    let rescheduledTo: String?
    let promptEmittedAt: String?
    let resolvedAt: String?

    enum CodingKeys: String, CodingKey {
        case id, status
        case eventId = "event_id"
        case scheduledStart = "scheduled_start"
        case rescheduledTo = "rescheduled_to"
        case promptEmittedAt = "prompt_emitted_at"
        case resolvedAt = "resolved_at"
    }
}

struct TodoRecord: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let pointer: String
    let title: String
    let notes: String
    let status: String
    let dueAt: String?
    let shelfId: String?
    let shelfSlug: String?
    let tags: [String]
    let createdAt: String
    let updatedAt: String
    let version: Int

    enum CodingKeys: String, CodingKey {
        case id, pointer, title, notes, status, tags, version
        case dueAt = "due_at"
        case shelfId = "shelf_id"
        case shelfSlug = "shelf_slug"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

struct ReminderTargetRef: Codable, Sendable, Hashable {
    let targetType: String
    let targetId: String
    let pointer: String

    enum CodingKeys: String, CodingKey {
        case pointer
        case targetType = "target_type"
        case targetId = "target_id"
    }
}

struct ReminderRecord: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let pointer: String
    let message: String
    let triggerAt: String
    let recurrence: RecurrenceRule?
    let status: String
    let targets: [ReminderTargetRef]
    let lastTriggeredAt: String?
    let createdAt: String
    let updatedAt: String
    let version: Int

    enum CodingKeys: String, CodingKey {
        case id, pointer, message, recurrence, status, targets, version
        case triggerAt = "trigger_at"
        case lastTriggeredAt = "last_triggered_at"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

struct PendingPromptRecord: Codable, Sendable, Identifiable, Hashable {
    let id: String
    let kind: String
    let payload: [String: JSONValue]
    let status: String
    let createdAt: String
    let resolvedAt: String?

    enum CodingKeys: String, CodingKey {
        case id, kind, payload, status
        case createdAt = "created_at"
        case resolvedAt = "resolved_at"
    }

    var message: String {
        if let msg = payload["message"]?.stringValue, !msg.isEmpty {
            return msg
        }
        switch kind {
        case "reminder_due":
            return "Reminder due"
        case "confirm_event_closure":
            return "Confirm event completion"
        case "confirm_action":
            return "Confirm action"
        default:
            return kind
        }
    }

    var options: [PromptOption] {
        guard let arr = payload["options"]?.arrayValue else {
            return fallbackOptions
        }
        let parsed: [PromptOption] = arr.compactMap { item in
            guard let obj = item.objectValue,
                  let id = obj["id"]?.stringValue,
                  let label = obj["label"]?.stringValue else { return nil }
            return PromptOption(id: id, label: label)
        }
        return parsed.isEmpty ? fallbackOptions : parsed
    }

    private var fallbackOptions: [PromptOption] {
        switch kind {
        case "reminder_due":
            return [
                PromptOption(id: "complete", label: "Done"),
                PromptOption(id: "dismiss", label: "Dismiss")
            ]
        case "confirm_event_closure":
            return [
                PromptOption(id: "close", label: "Mark Closed"),
                PromptOption(id: "skip", label: "Skip")
            ]
        default:
            return [
                PromptOption(id: "cancel", label: "Cancel")
            ]
        }
    }

    var isRecurringReminder: Bool {
        payload["is_recurring"]?.boolValue ?? false
    }

    var targetPointers: [String] {
        guard let arr = payload["targets"]?.arrayValue else { return [] }
        return arr.compactMap { $0.objectValue?["pointer"]?.stringValue }
    }

    var affectedBooks: [String] {
        payload["affected_books"]?.stringArray ?? []
    }

    var affectedReminders: [String] {
        payload["affected_reminders"]?.stringArray ?? []
    }
}

struct SearchResultRecord: Codable, Sendable, Identifiable, Hashable {
    let entityType: String
    let entityId: String
    let pointer: String
    let title: String
    let snippet: String
    let shelfId: String?
    let tags: [String]
    let temporalAt: String?
    let score: Double
    let vectorScore: Double?
    let keywordOverlap: Double
    let matchedBy: [String]

    var id: String { "\(entityType)|\(entityId)" }

    enum CodingKeys: String, CodingKey {
        case pointer, title, snippet, tags, score
        case entityType = "entity_type"
        case entityId = "entity_id"
        case shelfId = "shelf_id"
        case temporalAt = "temporal_at"
        case vectorScore = "vector_score"
        case keywordOverlap = "keyword_overlap"
        case matchedBy = "matched_by"
    }
}

// MARK: - Settings & Health

struct SuggestionToggles: Codable, Sendable, Hashable {
    var suggestSaveNote: Bool
    var suggestNewBook: Bool
    var suggestNewShelf: Bool

    enum CodingKeys: String, CodingKey {
        case suggestSaveNote = "suggest_save_note"
        case suggestNewBook = "suggest_new_book"
        case suggestNewShelf = "suggest_new_shelf"
    }
}

struct UpsertConfig: Codable, Sendable, Hashable {
    var autoUpdateExisting: Bool
    var relatedLimit: Int
    var similarityBlockThreshold: Double
    var keywordOverlapThreshold: Double

    enum CodingKeys: String, CodingKey {
        case autoUpdateExisting = "auto_update_existing"
        case relatedLimit = "related_limit"
        case similarityBlockThreshold = "similarity_block_threshold"
        case keywordOverlapThreshold = "keyword_overlap_threshold"
    }
}

struct LLMConfig: Codable, Sendable, Hashable {
    var provider: String
    var baseURL: String
    var apiKey: String
    var model: String
    var timeoutSeconds: Double
    var maxTokens: Int
    var temperature: Double
    var topP: Double?
    var topK: Int?
    var reasoningEffort: String?
    var reasoningBudget: Int?
    var useChatTemplateKwargs: Bool

    enum CodingKeys: String, CodingKey {
        case provider, model, temperature
        case baseURL = "base_url"
        case apiKey = "api_key"
        case timeoutSeconds = "timeout_seconds"
        case maxTokens = "max_tokens"
        case topP = "top_p"
        case topK = "top_k"
        case reasoningEffort = "reasoning_effort"
        case reasoningBudget = "reasoning_budget"
        case useChatTemplateKwargs = "use_chat_template_kwargs"
    }
}

struct EmbeddingConfig: Codable, Sendable, Hashable {
    var provider: String
    var fastembedModel: String
    var baseURL: String
    var apiKey: String
    var model: String
    var timeoutSeconds: Double
    var dimension: Int

    enum CodingKeys: String, CodingKey {
        case provider, model, dimension
        case fastembedModel = "fastembed_model"
        case baseURL = "base_url"
        case apiKey = "api_key"
        case timeoutSeconds = "timeout_seconds"
    }
}

struct RuntimeSettings: Codable, Sendable, Hashable {
    var suggestions: SuggestionToggles
    var upsert: UpsertConfig
    var llm: LLMConfig
    var embeddings: EmbeddingConfig
    var schedulerIntervalSeconds: Double
    var defaultTimezone: String

    enum CodingKeys: String, CodingKey {
        case suggestions, upsert, llm, embeddings
        case schedulerIntervalSeconds = "scheduler_interval_seconds"
        case defaultTimezone = "default_timezone"
    }
}

struct HealthResponse: Codable, Sendable {
    let status: String
    let version: String
    let dbPath: String
    let sqliteVecEnabled: Bool
    let embeddingProvider: String
    let embeddingModel: String?
    let embeddingsEnabled: Bool
    let llm: [String: JSONValue]

    enum CodingKeys: String, CodingKey {
        case status, version, llm
        case dbPath = "db_path"
        case sqliteVecEnabled = "sqlite_vec_enabled"
        case embeddingProvider = "embedding_provider"
        case embeddingModel = "embedding_model"
        case embeddingsEnabled = "embeddings_enabled"
    }

    var llmReachable: Bool {
        llm["ok"]?.boolValue ?? llm["reachable"]?.boolValue ?? false
    }
}

// MARK: - Formatting Helpers

enum DateFormatters {
    private static let isoWithFractionalStyle = Date.ISO8601FormatStyle(includingFractionalSeconds: true)
    private static let isoStandardStyle = Date.ISO8601FormatStyle(includingFractionalSeconds: false)

    static func parse(_ raw: String?) -> Date? {
        guard let raw, !raw.isEmpty else { return nil }
        return (try? isoWithFractionalStyle.parse(raw))
            ?? (try? isoStandardStyle.parse(raw))
    }

    static func formatDisplay(_ raw: String?) -> String {
        guard let date = parse(raw) else { return raw ?? "—" }
        return date.formatted(date: .abbreviated, time: .shortened)
    }

    static func formatDisplayWithRelative(_ raw: String?) -> String {
        guard let date = parse(raw) else { return raw ?? "—" }
        let formatted = date.formatted(date: .abbreviated, time: .shortened)
        let formatter = RelativeDateTimeFormatter()
        formatter.unitsStyle = .short
        let rel = formatter.localizedString(for: date, relativeTo: Date())
        return "\(formatted) (\(rel))"
    }

    static func formatEventRange(startRaw: String?, endRaw: String?) -> String {
        guard let start = parse(startRaw) else { return startRaw ?? "—" }
        guard let end = parse(endRaw) else { return formatDisplayWithRelative(startRaw) }
        let cal = Calendar.current
        let startStr = start.formatted(date: .abbreviated, time: .shortened)
        let endStr = cal.isDate(start, inSameDayAs: end)
            ? end.formatted(date: .omitted, time: .shortened)
            : end.formatted(date: .abbreviated, time: .shortened)
        let formatter = RelativeDateTimeFormatter()
        formatter.unitsStyle = .short
        let rel = formatter.localizedString(for: start, relativeTo: Date())
        return "\(startStr) – \(endStr) (\(rel))"
    }

    static func formatISO(_ date: Date) -> String {
        isoStandardStyle.format(date)
    }
}
