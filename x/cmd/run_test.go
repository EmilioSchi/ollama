package cmd

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/x/agent"
	"github.com/ollama/ollama/x/tools"
)

func TestChatPreservesAssistantRoleAfterToolContinuation(t *testing.T) {
	var requestCount int
	var requests []api.ChatRequest
	originalClient := http.DefaultClient
	http.DefaultClient = &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path != "/api/chat" {
				t.Fatalf("unexpected path: %s", r.URL.Path)
			}
			var req api.ChatRequest
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Fatalf("failed to decode request: %v", err)
			}
			requests = append(requests, req)

			requestCount++
			var sb strings.Builder

			switch requestCount {
			case 1:
				writeChatStream(t, &sb, api.ChatResponse{
					Message: api.Message{
						Role: "assistant",
						ToolCalls: []api.ToolCall{{
							ID: "call_plan",
							Function: api.ToolCallFunction{
								Name: "plan",
								Arguments: newToolArgs(map[string]any{
									"tasks": []string{"Break down the task"},
								}),
							},
						}},
					},
					Done: true,
				})
			case 2:
				writeChatStream(t, &sb, api.ChatResponse{
					Message: api.Message{Content: "Continuing after the tool."},
					Done:    true,
				})
			default:
				t.Fatalf("unexpected chat request %d", requestCount)
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/x-ndjson"}},
				Body:       io.NopCloser(strings.NewReader(sb.String())),
				Request:    r,
			}, nil
		}),
	}
	defer func() {
		http.DefaultClient = originalClient
	}()

	t.Setenv("OLLAMA_HOST", "http://ollama.test")

	originalApproval := requestToolApproval
	var approvalRequests int
	requestToolApproval = func(_ *agent.ApprovalManager, toolName string, _ map[string]any, options agent.ApprovalPromptOptions) (agent.ApprovalResult, error) {
		approvalRequests++
		if toolName != "plan" {
			t.Fatalf("unexpected approval request for %s", toolName)
		}
		if !options.ReviewOnly {
			t.Fatal("expected plan approval to be review-only")
		}
		return agent.ApprovalResult{Decision: agent.ApprovalOnce}, nil
	}
	defer func() {
		requestToolApproval = originalApproval
	}()

	registry := tools.NewRegistry()
	registry.RegisterPlan(nil)
	messages := []api.Message{{Role: "user", Content: "Use the plan tool first."}}
	var messagesOut []api.Message

	assistant, err := Chat(context.Background(), RunOptions{
		Model:       "test-model",
		Messages:    messages,
		MessagesOut: &messagesOut,
		Tools:       registry,
		YoloMode:    true,
	})
	if err != nil {
		t.Fatalf("unexpected chat error: %v", err)
	}
	if assistant == nil {
		t.Fatal("expected assistant message")
	}
	if assistant.Role != "assistant" {
		t.Fatalf("expected final assistant role to remain assistant, got %q", assistant.Role)
	}
	if assistant.Content != "Continuing after the tool." {
		t.Fatalf("unexpected assistant content: %q", assistant.Content)
	}
	if requestCount != 2 {
		t.Fatalf("expected two chat requests, got %d", requestCount)
	}
	if approvalRequests != 1 {
		t.Fatalf("expected one plan approval request, got %d", approvalRequests)
	}
	if len(requests) != 2 {
		t.Fatalf("expected two captured requests, got %d", len(requests))
	}
	secondMessages := requests[1].Messages
	if len(secondMessages) != 5 {
		t.Fatalf("expected second request to include plan reminder plus tool history, got %#v", secondMessages)
	}
	if secondMessages[0].Role != "system" {
		t.Fatalf("expected plan reminder system message first, got %#v", secondMessages[0])
	}
	if secondMessages[1].Role != "user" {
		t.Fatalf("expected user message after reminder, got %#v", secondMessages[1])
	}
	if secondMessages[2].Role != "assistant" || len(secondMessages[2].ToolCalls) != 1 {
		t.Fatalf("expected assistant tool-call message in second request, got %#v", secondMessages[2])
	}
	if secondMessages[3].Role != "tool" || secondMessages[3].ToolName != "plan" || secondMessages[3].ToolCallID != "call_plan" {
		t.Fatalf("expected named tool result as final continuation input, got %#v", secondMessages[3])
	}
	if secondMessages[4].Role != "user" || !strings.Contains(secondMessages[4].Content, "Continue the original user request") {
		t.Fatalf("expected transient continuation instruction after tool result, got %#v", secondMessages[4])
	}

	if len(messagesOut) != 4 {
		t.Fatalf("expected full persisted history, got %d messages: %#v", len(messagesOut), messagesOut)
	}
	if messagesOut[1].Role != "assistant" || len(messagesOut[1].ToolCalls) != 1 {
		t.Fatalf("expected assistant tool-call message, got %#v", messagesOut[1])
	}
	if messagesOut[2].Role != "tool" || messagesOut[2].ToolName != "plan" || messagesOut[2].ToolCallID != "call_plan" {
		t.Fatalf("expected named tool result message, got %#v", messagesOut[2])
	}
	if messagesOut[3].Role != "assistant" {
		t.Fatalf("expected final assistant in history, got %#v", messagesOut[3])
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func writeChatStream(t *testing.T, w io.Writer, resp api.ChatResponse) {
	t.Helper()

	if err := json.NewEncoder(w).Encode(resp); err != nil {
		t.Fatalf("failed to encode response: %v", err)
	}
}

func newToolArgs(values map[string]any) api.ToolCallFunctionArguments {
	args := api.NewToolCallFunctionArguments()
	for key, value := range values {
		args.Set(key, value)
	}
	return args
}

func TestIsLocalModel(t *testing.T) {
	tests := []struct {
		name      string
		modelName string
		expected  bool
	}{
		{
			name:      "local model without suffix",
			modelName: "llama3.2",
			expected:  true,
		},
		{
			name:      "local model with version",
			modelName: "qwen2.5:7b",
			expected:  true,
		},
		{
			name:      "cloud model",
			modelName: "gpt-oss:latest-cloud",
			expected:  false,
		},
		{
			name:      "cloud model with :cloud suffix",
			modelName: "gpt-oss:cloud",
			expected:  false,
		},
		{
			name:      "cloud model with version",
			modelName: "gpt-oss:20b-cloud",
			expected:  false,
		},
		{
			name:      "cloud model with version and :cloud suffix",
			modelName: "gpt-oss:20b:cloud",
			expected:  false,
		},
		{
			name:      "empty model name",
			modelName: "",
			expected:  true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := isLocalModel(tt.modelName)
			if result != tt.expected {
				t.Errorf("isLocalModel(%q) = %v, expected %v", tt.modelName, result, tt.expected)
			}
		})
	}
}

func TestIsLocalServer(t *testing.T) {
	tests := []struct {
		name     string
		host     string
		expected bool
	}{
		{
			name:     "empty host (default)",
			host:     "",
			expected: true,
		},
		{
			name:     "localhost",
			host:     "http://localhost:11434",
			expected: true,
		},
		{
			name:     "127.0.0.1",
			host:     "http://127.0.0.1:11434",
			expected: true,
		},
		{
			name:     "custom port on localhost",
			host:     "http://localhost:8080",
			expected: true, // localhost is always considered local
		},
		{
			name:     "remote host",
			host:     "http://ollama.example.com:11434",
			expected: true, // has :11434
		},
		{
			name:     "remote host different port",
			host:     "http://ollama.example.com:8080",
			expected: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_HOST", tt.host)
			result := isLocalServer()
			if result != tt.expected {
				t.Errorf("isLocalServer() with OLLAMA_HOST=%q = %v, expected %v", tt.host, result, tt.expected)
			}
		})
	}
}

func TestTruncateToolOutput(t *testing.T) {
	// Create outputs of different sizes
	localLimitOutput := make([]byte, 20000)   // > 4k tokens (16k chars)
	defaultLimitOutput := make([]byte, 50000) // > 10k tokens (40k chars)
	for i := range localLimitOutput {
		localLimitOutput[i] = 'a'
	}
	for i := range defaultLimitOutput {
		defaultLimitOutput[i] = 'b'
	}

	tests := []struct {
		name          string
		output        string
		modelName     string
		host          string
		shouldTrim    bool
		expectedLimit int
	}{
		{
			name:          "short output local model",
			output:        "hello world",
			modelName:     "llama3.2",
			host:          "",
			shouldTrim:    false,
			expectedLimit: localModelTokenLimit,
		},
		{
			name:          "long output local model - trimmed at 4k",
			output:        string(localLimitOutput),
			modelName:     "llama3.2",
			host:          "",
			shouldTrim:    true,
			expectedLimit: localModelTokenLimit,
		},
		{
			name:          "long output cloud model - uses 10k limit",
			output:        string(localLimitOutput), // 20k chars, under 10k token limit
			modelName:     "gpt-oss:latest-cloud",
			host:          "",
			shouldTrim:    false,
			expectedLimit: defaultTokenLimit,
		},
		{
			name:          "very long output cloud model - trimmed at 10k",
			output:        string(defaultLimitOutput),
			modelName:     "gpt-oss:latest-cloud",
			host:          "",
			shouldTrim:    true,
			expectedLimit: defaultTokenLimit,
		},
		{
			name:          "long output remote server - uses 10k limit",
			output:        string(localLimitOutput),
			modelName:     "llama3.2",
			host:          "http://remote.example.com:8080",
			shouldTrim:    false,
			expectedLimit: defaultTokenLimit,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_HOST", tt.host)
			result := truncateToolOutput(tt.output, tt.modelName)

			if tt.shouldTrim {
				maxLen := tt.expectedLimit * charsPerToken
				if len(result) > maxLen+50 { // +50 for the truncation message
					t.Errorf("expected output to be truncated to ~%d chars, got %d", maxLen, len(result))
				}
				if result == tt.output {
					t.Error("expected output to be truncated but it wasn't")
				}
			} else {
				if result != tt.output {
					t.Error("expected output to not be truncated")
				}
			}
		})
	}
}

func TestMessagesWithPlanReminder_NoPlan(t *testing.T) {
	messages := []api.Message{{Role: "user", Content: "hello"}}
	registry := tools.NewRegistry()

	got := messagesWithPlanReminder(messages, registry)
	if len(got) != 1 {
		t.Fatalf("expected unchanged messages, got %d", len(got))
	}
	if !reflect.DeepEqual(got[0], messages[0]) {
		t.Fatalf("expected original message, got %#v", got[0])
	}
}

func TestMessagesWithPlanReminder_InjectsTransientSystemMessage(t *testing.T) {
	messages := make([]api.Message, 1, 3)
	messages[0] = api.Message{Role: "user", Content: "hello"}
	registry := tools.NewRegistry()
	state := &tools.PlanState{}
	state.Add(tools.PlanTask{Title: "Inspect the tool registry"})
	registry.RegisterPlan(state)

	got := messagesWithPlanReminder(messages, registry)
	if len(got) != 2 {
		t.Fatalf("expected 2 request messages, got %d", len(got))
	}
	if got[0].Role != "system" {
		t.Fatalf("expected injected system message first, got role %q", got[0].Role)
	}
	if !strings.Contains(got[0].Content, "Current plan:") || !strings.Contains(got[0].Content, "1. Inspect the tool registry") {
		t.Fatalf("unexpected plan reminder content: %q", got[0].Content)
	}
	if !reflect.DeepEqual(got[1], messages[0]) {
		t.Fatalf("expected original message after reminder, got %#v", got[1])
	}

	if len(messages) != 1 {
		t.Fatalf("expected original messages length to remain 1, got %d", len(messages))
	}
	extended := messages[:2]
	if !reflect.DeepEqual(extended[1], api.Message{}) {
		t.Fatalf("expected original backing array not to be mutated, got %#v", extended[1])
	}
}

func TestMessagesWithPlanReminder_MergesExistingSystemMessage(t *testing.T) {
	messages := []api.Message{
		{Role: "system", Content: "Be concise."},
		{Role: "user", Content: "hello"},
	}
	registry := tools.NewRegistry()
	state := &tools.PlanState{}
	state.Add(tools.PlanTask{Title: "Do the work"})
	registry.RegisterPlan(state)

	got := messagesWithPlanReminder(messages, registry)
	if len(got) != 2 {
		t.Fatalf("expected existing system message to be reused, got %d messages", len(got))
	}
	if got[0].Role != "system" {
		t.Fatalf("expected first message to remain system, got %q", got[0].Role)
	}
	if !strings.Contains(got[0].Content, "Be concise.") || !strings.Contains(got[0].Content, "1. Do the work") {
		t.Fatalf("expected merged system content, got %q", got[0].Content)
	}
	if messages[0].Content != "Be concise." {
		t.Fatalf("expected original system message not to mutate, got %q", messages[0].Content)
	}
}

func TestMessagesWithPlanReminder_ResetClearsReminder(t *testing.T) {
	registry := tools.NewRegistry()
	state := &tools.PlanState{}
	state.Add(tools.PlanTask{Title: "Temporary task"})
	registry.RegisterPlan(state)
	registry.ResetPlan()

	got := messagesWithPlanReminder([]api.Message{{Role: "user", Content: "hello"}}, registry)
	if len(got) != 1 {
		t.Fatalf("expected no reminder after reset, got %d messages", len(got))
	}
}

func TestMessagesWithPlanReminder_TruncatesLongPlanContent(t *testing.T) {
	registry := tools.NewRegistry()
	state := &tools.PlanState{}
	state.Add(tools.PlanTask{
		Title:   "Huge task",
		Details: strings.Repeat("details ", planReminderTokenLimit*charsPerToken),
	})
	registry.RegisterPlan(state)

	got := messagesWithPlanReminder([]api.Message{{Role: "user", Content: "hello"}}, registry)
	if len(got) != 2 {
		t.Fatalf("expected plan reminder plus user message, got %#v", got)
	}
	if !strings.Contains(got[0].Content, "plan content truncated for request") {
		t.Fatalf("expected truncated plan marker, got content length %d", len(got[0].Content))
	}
	if len(got[0].Content) > planReminderTokenLimit*charsPerToken+100 {
		t.Fatalf("expected plan reminder to be capped, got length %d", len(got[0].Content))
	}
}

func TestMessagesForRequest_AppendsTransientContinuationAfterToolResult(t *testing.T) {
	messages := []api.Message{
		{Role: "user", Content: "Use a tool"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			ID: "call_plan",
			Function: api.ToolCallFunction{
				Name:      "plan",
				Arguments: newToolArgs(map[string]any{"done": true}),
			},
		}}},
		{Role: "tool", Content: "Task done", ToolName: "plan", ToolCallID: "call_plan"},
	}

	got := messagesForRequest(messages, nil, "llama3.2")
	if len(got) != 4 {
		t.Fatalf("expected transient continuation message, got %#v", got)
	}
	if got[3].Role != "user" || !strings.Contains(got[3].Content, "Continue the original user request") {
		t.Fatalf("unexpected continuation message: %#v", got[3])
	}
	if len(messages) != 3 {
		t.Fatalf("expected original messages not to be mutated, got %d", len(messages))
	}
}

func TestMessagesForRequest_TruncatesToolMessagesWithoutMutatingHistory(t *testing.T) {
	longToolContent := strings.Repeat("x", requestToolContentTokenLimit*charsPerToken*2)
	messages := []api.Message{
		{Role: "user", Content: "Use a tool"},
		{Role: "tool", Content: longToolContent, ToolName: "bash", ToolCallID: "call_1"},
	}

	got := messagesForRequest(messages, nil, "llama3.2")
	if len(got) != 3 {
		t.Fatalf("expected continuation after capped tool result, got %#v", got)
	}
	if got[1].Role != "tool" {
		t.Fatalf("expected capped tool message at index 1, got %#v", got[1])
	}
	if !strings.Contains(got[1].Content, "tool output truncated for request") {
		t.Fatalf("expected capped tool content marker, got length %d", len(got[1].Content))
	}
	if got[1].Content == longToolContent {
		t.Fatal("expected request tool content to be capped")
	}
	if messages[1].Content != longToolContent {
		t.Fatal("expected original history not to be mutated")
	}
}

func TestMessagesForRequest_OmitsOlderToolContentWhenBudgetExceeded(t *testing.T) {
	longToolContent := strings.Repeat("x", requestToolContentTokenLimit*charsPerToken)
	messages := []api.Message{{Role: "user", Content: "Use tools"}}
	for i := 0; i < 5; i++ {
		messages = append(messages, api.Message{Role: "tool", Content: longToolContent, ToolName: "bash"})
	}

	got := messagesForRequest(messages, nil, "llama3.2")
	omitted := 0
	for _, message := range got {
		if strings.Contains(message.Content, "older tool result omitted") {
			omitted++
		}
	}
	if omitted == 0 {
		t.Fatalf("expected older tool content to be omitted, got %#v", got)
	}
}

func TestMessagesForRequest_DoesNotAppendContinuationAfterAssistant(t *testing.T) {
	messages := []api.Message{
		{Role: "user", Content: "hello"},
		{Role: "assistant", Content: "hi"},
	}

	got := messagesForRequest(messages, nil, "llama3.2")
	if len(got) != 2 {
		t.Fatalf("expected no continuation message, got %#v", got)
	}
}

func TestToolResultMessageIncludesToolNameAndID(t *testing.T) {
	args := api.NewToolCallFunctionArguments()
	args.Set("command", "echo hello")
	call := api.ToolCall{
		ID: "call_123",
		Function: api.ToolCallFunction{
			Name:      "bash",
			Arguments: args,
		},
	}

	got := toolResultMessage(call, "hello\n")
	if got.Role != "tool" {
		t.Fatalf("expected tool role, got %q", got.Role)
	}
	if got.Content != "hello\n" {
		t.Fatalf("expected content to be preserved, got %q", got.Content)
	}
	if got.ToolName != "bash" {
		t.Fatalf("expected tool name bash, got %q", got.ToolName)
	}
	if got.ToolCallID != "call_123" {
		t.Fatalf("expected tool call id call_123, got %q", got.ToolCallID)
	}
}

func TestMessagesWithFinalAssistantCopiesHistory(t *testing.T) {
	messages := make([]api.Message, 2, 3)
	messages[0] = api.Message{Role: "user", Content: "Use a tool"}
	messages[1] = api.Message{Role: "tool", Content: "done", ToolName: "plan"}
	assistant := api.Message{Role: "assistant", Content: "Finished"}

	got := messagesWithFinalAssistant(messages, assistant)
	if len(got) != 3 {
		t.Fatalf("expected 3 messages, got %d", len(got))
	}
	if !reflect.DeepEqual(got[2], assistant) {
		t.Fatalf("expected final assistant message, got %#v", got[2])
	}

	if len(messages) != 2 {
		t.Fatalf("expected original messages length to remain 2, got %d", len(messages))
	}
	extended := messages[:3]
	if !reflect.DeepEqual(extended[2], api.Message{}) {
		t.Fatalf("expected original backing array not to be mutated, got %#v", extended[2])
	}
}

func TestTraceMessagesSummary(t *testing.T) {
	args := newToolArgs(map[string]any{"tasks": []string{"Inspect"}})
	messages := []api.Message{
		{Role: "user", Content: "hello\nworld"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			ID: "call_1",
			Function: api.ToolCallFunction{
				Name:      "plan",
				Arguments: args,
			},
		}}},
		{Role: "tool", Content: "ok", ToolName: "plan", ToolCallID: "call_1"},
	}

	got := traceMessagesSummary(messages)
	for _, want := range []string{
		`0:user(content=11 preview="hello\\nworld")`,
		"1:assistant(toolCalls=[plan#call_1])",
		`2:tool(content=2 preview="ok")(toolName=plan)(toolCallID=call_1)`,
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("expected summary to contain %q, got %q", want, got)
		}
	}
}

func TestTracePreview(t *testing.T) {
	got := tracePreview("line one\nline two", 12)
	if got != "line one\\..." {
		t.Fatalf("unexpected preview: %q", got)
	}
}

func TestEnsureDisplayResponseLineBreak(t *testing.T) {
	t.Run("adds newline and resets state when mid-line", func(t *testing.T) {
		var out strings.Builder
		state := &displayResponseState{
			lineLength: 7,
			wordBuffer: "partial",
		}

		ensureDisplayResponseLineBreak(&out, state)

		if out.String() != "\n" {
			t.Fatalf("ensureDisplayResponseLineBreak() output = %q, want %q", out.String(), "\n")
		}
		if state.lineLength != 0 || state.wordBuffer != "" {
			t.Fatalf("ensureDisplayResponseLineBreak() did not reset state: %+v", state)
		}
	})

	t.Run("does nothing when already at line start", func(t *testing.T) {
		var out strings.Builder
		state := &displayResponseState{}

		ensureDisplayResponseLineBreak(&out, state)

		if out.String() != "" {
			t.Fatalf("ensureDisplayResponseLineBreak() output = %q, want empty", out.String())
		}
	})
}

func TestRenderToolOutput(t *testing.T) {
	t.Run("renders multiline output", func(t *testing.T) {
		var out strings.Builder

		renderToolOutput(&out, "line one\nline two")

		got := out.String()
		if !strings.Contains(got, "line one\n  line two") {
			t.Fatalf("renderToolOutput() output = %q, want indented multiline content", got)
		}
	})

	t.Run("truncates long output for display", func(t *testing.T) {
		var out strings.Builder
		renderToolOutput(&out, strings.Repeat("a", 1001))

		got := out.String()
		if !strings.Contains(got, "... (truncated)") {
			t.Fatalf("renderToolOutput() output = %q, want truncation marker", got)
		}
	})

	t.Run("ignores empty output", func(t *testing.T) {
		var out strings.Builder
		renderToolOutput(&out, "")

		if out.String() != "" {
			t.Fatalf("renderToolOutput() output = %q, want empty", out.String())
		}
	})
}
