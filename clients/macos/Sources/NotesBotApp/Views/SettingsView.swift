import SwiftUI

struct SettingsView: View {
    @Environment(AppState.self) private var appState

    @State private var serverURLInput = ""
    @State private var suggestSaveNote = false
    @State private var suggestNewBook = false
    @State private var suggestNewShelf = false

    @State private var autoUpdateExisting = false
    @State private var simThreshold = 0.85
    @State private var kwThreshold = 0.75

    @State private var llmBaseURL = "http://127.0.0.1:9931/v1"
    @State private var llmModel = "local-model"
    @State private var reasoningEffort = "none"
    @State private var reasoningBudget = 512

    @State private var embeddingProvider = "fastembed"
    @State private var defaultTimezone = "local"

    var body: some View {
        Form {
            Section("Core Service") {
                HStack {
                    TextField("Core URL", text: $serverURLInput)
                    Button("Connect") {
                        appState.serverURL = serverURLInput
                        appState.reconnect()
                    }
                }
                if let h = appState.health {
                    LabeledContent("Version", value: h.version)
                    LabeledContent("DB Path", value: h.dbPath)
                    LabeledContent("sqlite-vec", value: h.sqliteVecEnabled ? "Enabled" : "Cosine fallback")
                    LabeledContent("Embeddings", value: "\(h.embeddingProvider) (\(h.embeddingModel ?? "none"))")
                    LabeledContent("LLM Reachable", value: h.llmReachable ? "Yes" : "No")
                }
            }

            Section("Proactive Agent Suggestions") {
                Toggle("Suggest saving notes", isOn: $suggestSaveNote)
                Toggle("Suggest creating new books", isOn: $suggestNewBook)
                Toggle("Suggest creating new shelves", isOn: $suggestNewShelf)
            }

            Section("UpsertAgent Policy & Duplicate Guards") {
                Toggle("Allow autonomous updates (off = conservative, always ask)", isOn: $autoUpdateExisting)
                HStack {
                    Text("Cosine similarity block threshold")
                    Spacer()
                    Text(String(format: "%.2f", simThreshold))
                        .monospacedDigit()
                    Slider(value: $simThreshold, in: 0.5...0.99, step: 0.01)
                        .frame(width: 180)
                }
                HStack {
                    Text("Keyword overlap block threshold")
                    Spacer()
                    Text(String(format: "%.2f", kwThreshold))
                        .monospacedDigit()
                    Slider(value: $kwThreshold, in: 0.4...0.99, step: 0.01)
                        .frame(width: 180)
                }
            }

            Section("LLM (llama-server / OpenAI-compatible)") {
                TextField("Base URL", text: $llmBaseURL)
                TextField("Model", text: $llmModel)
                Picker("Reasoning effort", selection: $reasoningEffort) {
                    Text("None (fastest / default)").tag("none")
                    Text("Low").tag("low")
                    Text("Medium").tag("medium")
                    Text("High").tag("high")
                }
                Stepper("Reasoning budget: \(reasoningBudget)", value: $reasoningBudget, in: 0...4096, step: 128)
            }

            Section("Time & Date Context") {
                TextField("Timezone ('local' or IANA, e.g. Asia/Kolkata)", text: $defaultTimezone)
                HStack(spacing: 8) {
                    Button("Use system ('local')") { defaultTimezone = "local" }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    Button(TimeZone.current.identifier) { defaultTimezone = TimeZone.current.identifier }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    Button("UTC") { defaultTimezone = "UTC" }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }
            }

            Section("Embeddings Backend") {
                Picker("Provider", selection: $embeddingProvider) {
                    Text("Local fastembed (ONNX)").tag("fastembed")
                    Text("OpenAI-compatible HTTP (/v1/embeddings)").tag("openai_compatible")
                    Text("Disabled (FTS5 keywords only)").tag("none")
                }
            }

            Section {
                HStack {
                    Spacer()
                    Button("Save Settings") {
                        Task { await save() }
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
        }
        .formStyle(.grouped)
        .onAppear { loadFromState() }
        .onChange(of: appState.settings) { _, _ in loadFromState() }
    }

    private func loadFromState() {
        serverURLInput = appState.serverURL
        guard let s = appState.settings else { return }
        suggestSaveNote = s.suggestions.suggestSaveNote
        suggestNewBook = s.suggestions.suggestNewBook
        suggestNewShelf = s.suggestions.suggestNewShelf
        autoUpdateExisting = s.upsert.autoUpdateExisting
        simThreshold = s.upsert.similarityBlockThreshold
        kwThreshold = s.upsert.keywordOverlapThreshold
        llmBaseURL = s.llm.baseURL
        llmModel = s.llm.model
        reasoningEffort = s.llm.reasoningEffort ?? "none"
        reasoningBudget = s.llm.reasoningBudget ?? 512
        embeddingProvider = s.embeddings.provider
        defaultTimezone = s.defaultTimezone
    }

    private func save() async {
        let patch: [String: JSONValue] = [
            "suggestions": .object([
                "suggest_save_note": .bool(suggestSaveNote),
                "suggest_new_book": .bool(suggestNewBook),
                "suggest_new_shelf": .bool(suggestNewShelf)
            ]),
            "upsert": .object([
                "auto_update_existing": .bool(autoUpdateExisting),
                "similarity_block_threshold": .double(simThreshold),
                "keyword_overlap_threshold": .double(kwThreshold)
            ]),
            "llm": .object([
                "base_url": .string(llmBaseURL),
                "model": .string(llmModel),
                "reasoning_effort": .string(reasoningEffort),
                "reasoning_budget": .int(reasoningBudget)
            ]),
            "embeddings": .object([
                "provider": .string(embeddingProvider)
            ]),
            "default_timezone": .string(defaultTimezone)
        ]
        await appState.saveSettingsPatch(patch)
    }
}
