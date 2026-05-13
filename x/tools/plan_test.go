package tools

import (
	"strings"
	"testing"
)

func TestPlanTool_AddsMultipleTasksOnTop(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	result, err := tool.Execute(map[string]any{
		"tasks": []any{"Inspect the registry", "Wire the chat loop"},
	})
	if err != nil {
		t.Fatalf("unexpected add error: %v", err)
	}
	if !strings.Contains(result, "2 tasks added") {
		t.Fatalf("expected add confirmation, got %q", result)
	}

	tasks := state.Snapshot()
	if len(tasks) != 2 {
		t.Fatalf("expected 2 tasks, got %d", len(tasks))
	}
	if tasks[0].Title != "Inspect the registry" || tasks[1].Title != "Wire the chat loop" {
		t.Fatalf("tasks out of order: %#v", tasks)
	}
}

func TestPlanTool_AddsStructuredTasksWithDetails(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	_, err := tool.Execute(map[string]any{
		"tasks": []any{
			map[string]any{
				"title":  "Inspect the registry",
				"detail": "Check the registration path and tests before editing.",
			},
		},
	})
	if err != nil {
		t.Fatalf("unexpected add error: %v", err)
	}

	tasks := state.Snapshot()
	if len(tasks) != 1 {
		t.Fatalf("expected 1 task, got %#v", tasks)
	}
	if tasks[0].Title != "Inspect the registry" {
		t.Fatalf("unexpected title: %#v", tasks[0])
	}
	if tasks[0].Details != "Check the registration path and tests before editing." {
		t.Fatalf("unexpected details: %#v", tasks[0])
	}
}

func TestPlanTool_AcceptsLegacyDetailsField(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	_, err := tool.Execute(map[string]any{
		"tasks": []any{
			map[string]any{
				"title":   "Inspect the registry",
				"details": "Legacy details field.",
			},
		},
	})
	if err != nil {
		t.Fatalf("unexpected add error: %v", err)
	}

	tasks := state.Snapshot()
	if len(tasks) != 1 || tasks[0].Details != "Legacy details field." {
		t.Fatalf("expected legacy details field to be accepted, got %#v", tasks)
	}
}

func TestPlanTool_AddsSingleTaskOnTopOfExistingPlan(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	state.Add(PlanTask{Title: "Existing task"})
	_, err := tool.Execute(map[string]any{
		"tasks": []any{"New first task"},
	})
	if err != nil {
		t.Fatalf("unexpected add error: %v", err)
	}

	tasks := state.Snapshot()
	want := []string{"New first task", "Existing task"}
	if len(tasks) != len(want) {
		t.Fatalf("expected %d tasks, got %#v", len(want), tasks)
	}
	for i := range want {
		if tasks[i].Title != want[i] {
			t.Fatalf("tasks out of order: got %#v want %#v", tasks, want)
		}
	}
}

func TestPlanTool_RejectsMultipleNewTasksWhenPlanExists(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	state.Add(PlanTask{Title: "Existing task"})
	result, err := tool.Execute(map[string]any{
		"tasks": []any{"New first task", "New second task"},
	})
	if err != nil {
		t.Fatalf("unexpected rejection error: %v", err)
	}
	for _, want := range []string{
		"Plan update rejected",
		"add only one new task at a time",
		"1. Existing task",
	} {
		if !strings.Contains(result, want) {
			t.Fatalf("expected rejection result to contain %q, got %q", want, result)
		}
	}

	tasks := state.Snapshot()
	if len(tasks) != 1 || tasks[0].Title != "Existing task" {
		t.Fatalf("expected existing plan to remain unchanged, got %#v", tasks)
	}
}

func TestPlanTool_SkipsDuplicateTaskTitles(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	state.Add(PlanTask{Title: "Inspect registry", Details: "Original details"})
	result, err := tool.Execute(map[string]any{
		"tasks": []any{
			map[string]any{"title": "  inspect   registry  ", "detail": "Different details"},
		},
	})
	if err == nil {
		t.Fatal("expected duplicate-only add error")
	}
	if result != "" {
		t.Fatalf("expected no result on duplicate-only error, got %q", result)
	}

	tasks := state.Snapshot()
	if len(tasks) != 1 || tasks[0].Title != "Inspect registry" {
		t.Fatalf("unexpected tasks: %#v", tasks)
	}
}

func TestPlanTool_DoneRemovesTopTask(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	state.Add(PlanTask{Title: "Current task"}, PlanTask{Title: "Next task"})
	result, err := tool.Execute(map[string]any{"done": true})
	if err != nil {
		t.Fatalf("unexpected done error: %v", err)
	}
	if !strings.Contains(result, "Completed current task: Current task") {
		t.Fatalf("expected first task to be completed, got %q", result)
	}

	tasks := state.Snapshot()
	if len(tasks) != 1 || tasks[0].Title != "Next task" {
		t.Fatalf("expected only next task to remain, got %#v", tasks)
	}
}

func TestPlanTool_DoneThenAddsSingleTaskWhenPlanRemains(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	state.Add(PlanTask{Title: "Current task"}, PlanTask{Title: "Later task"})
	result, err := tool.Execute(map[string]any{
		"done":  true,
		"tasks": []any{"Replacement task"},
	})
	if err != nil {
		t.Fatalf("unexpected done plus add error: %v", err)
	}
	if !strings.Contains(result, "Completed current task: Current task") || !strings.Contains(result, "Task added") {
		t.Fatalf("unexpected result: %q", result)
	}

	tasks := state.Snapshot()
	want := []string{"Replacement task", "Later task"}
	if len(tasks) != len(want) {
		t.Fatalf("expected %d tasks, got %#v", len(want), tasks)
	}
	for i := range want {
		if tasks[i].Title != want[i] {
			t.Fatalf("tasks out of order: got %#v want %#v", tasks, want)
		}
	}
}

func TestPlanTool_DoneRejectsMultipleTasksWhenPlanRemains(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	state.Add(PlanTask{Title: "Current task"}, PlanTask{Title: "Later task"})
	result, err := tool.Execute(map[string]any{
		"done":  true,
		"tasks": []any{"Replacement task", "Follow-up task"},
	})
	if err != nil {
		t.Fatalf("unexpected done plus rejection error: %v", err)
	}
	for _, want := range []string{
		"Completed current task: Current task",
		"Plan update rejected",
		"add only one new task at a time",
		"1. Later task",
	} {
		if !strings.Contains(result, want) {
			t.Fatalf("expected result to contain %q, got %q", want, result)
		}
	}

	tasks := state.Snapshot()
	if len(tasks) != 1 || tasks[0].Title != "Later task" {
		t.Fatalf("expected only later task to remain, got %#v", tasks)
	}
}

func TestPlanTool_DoneAllowsMultipleTasksWhenPlanBecomesEmpty(t *testing.T) {
	state := &PlanState{}
	tool := &PlanTool{State: state}

	state.Add(PlanTask{Title: "Only task"})
	result, err := tool.Execute(map[string]any{
		"done":  true,
		"tasks": []any{"Replacement task", "Follow-up task"},
	})
	if err != nil {
		t.Fatalf("unexpected done plus add error: %v", err)
	}
	if !strings.Contains(result, "Completed current task: Only task") || !strings.Contains(result, "2 tasks added") {
		t.Fatalf("unexpected result: %q", result)
	}

	tasks := state.Snapshot()
	want := []string{"Replacement task", "Follow-up task"}
	if len(tasks) != len(want) {
		t.Fatalf("expected %d tasks, got %#v", len(want), tasks)
	}
	for i := range want {
		if tasks[i].Title != want[i] {
			t.Fatalf("tasks out of order: got %#v want %#v", tasks, want)
		}
	}
}

func TestPlanTool_DoneEmptyPlan(t *testing.T) {
	tool := &PlanTool{State: &PlanState{}}

	result, err := tool.Execute(map[string]any{"done": true})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !strings.Contains(result, "No current task to mark done") {
		t.Fatalf("expected empty plan message, got %q", result)
	}
	if !strings.Contains(result, "Plan is empty") {
		t.Fatalf("expected empty plan state, got %q", result)
	}
}

func TestPlanTool_Validation(t *testing.T) {
	tool := &PlanTool{State: &PlanState{}}

	tests := []struct {
		name string
		args map[string]any
	}{
		{
			name: "missing tasks and done",
			args: map[string]any{},
		},
		{
			name: "done is not boolean",
			args: map[string]any{"done": "true"},
		},
		{
			name: "tasks is not array",
			args: map[string]any{"tasks": "Inspect"},
		},
		{
			name: "tasks is empty",
			args: map[string]any{"tasks": []any{}},
		},
		{
			name: "task is empty",
			args: map[string]any{"tasks": []any{"Inspect", " "}},
		},
		{
			name: "task is not string or object",
			args: map[string]any{"tasks": []any{"Inspect", 1}},
		},
		{
			name: "task title is missing",
			args: map[string]any{"tasks": []any{map[string]any{"detail": "No title"}}},
		},
		{
			name: "task detail is not string",
			args: map[string]any{"tasks": []any{map[string]any{"title": "Inspect", "detail": 1}}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := tool.Execute(tt.args); err == nil {
				t.Fatal("expected validation error")
			}
		})
	}
}

func TestPlanTool_Schema(t *testing.T) {
	tool := &PlanTool{State: &PlanState{}}

	schema := tool.Schema()
	if schema.Name != "plan" {
		t.Errorf("expected name 'plan', got %q", schema.Name)
	}
	if schema.Parameters.Type != "object" {
		t.Errorf("expected parameters type 'object', got %q", schema.Parameters.Type)
	}
	if _, ok := schema.Parameters.Properties.Get("tasks"); !ok {
		t.Error("expected tasks property")
	}
	tasks, _ := schema.Parameters.Properties.Get("tasks")
	items, ok := tasks.Items.(map[string]any)
	if !ok || items["type"] != "object" {
		t.Fatalf("expected tasks items to be objects, got %#v", tasks.Items)
	}
	if _, ok := schema.Parameters.Properties.Get("done"); !ok {
		t.Error("expected done property")
	}
	if _, ok := schema.Parameters.Properties.Get("action"); ok {
		t.Error("did not expect action property")
	}
	if _, ok := schema.Parameters.Properties.Get("description"); ok {
		t.Error("did not expect description property")
	}
}

func TestPlanState_Content(t *testing.T) {
	state := &PlanState{}
	state.Add(
		PlanTask{Title: "First", Details: "Use the registry tests to confirm behavior."},
		PlanTask{Title: "Second", Details: "This detail should not appear while it is a future task."},
	)

	content := state.Content()
	for _, want := range []string{
		"Current plan:",
		"Main task (do now):",
		"1. First",
		"Implementation details:",
		"Use the registry tests to confirm behavior.",
		"Future tasks (do later, not now):",
		"2. Second",
		"The main task is item 1",
		"Future tasks are context only",
		"do not execute them until they become item 1",
		"done: true",
		"tasks: [{title, detail}]",
		"add at most one new task at a time",
		"push new priority tasks on top",
		"Continue executing the user's request",
	} {
		if !strings.Contains(content, want) {
			t.Fatalf("expected content to contain %q, got %q", want, content)
		}
	}
	if strings.Contains(content, "This detail should not appear") {
		t.Fatalf("future task details should not be included, got %q", content)
	}
}
