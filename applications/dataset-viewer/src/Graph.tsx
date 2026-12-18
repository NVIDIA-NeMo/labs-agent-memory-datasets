/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useMemo, useState } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  Handle,
  Position,
  MarkerType,
  Panel,
  type Node,
  type NodeProps,
  type Connection,
} from "@xyflow/react";
import { graphlib, layout } from "@dagrejs/dagre";
import { Badge, Paper, Text, Button } from "@mantine/core";
import type { Row } from "./model";

type FlowNode = Node<{
  title: string;
  detail: string;
  kind: "step" | "fact";
  index?: number;
  flagged?: boolean;
  connectable?: boolean;
}>;
export type Selection = { kind: "step" | "fact"; id: string };
function Card({ data, selected }: NodeProps<FlowNode>) {
  const handleStyle = data.connectable ? undefined : { opacity: 0, pointerEvents: "none" as const };
  return (
    <Paper
      className={`flow-card ${data.kind} ${selected ? "selected" : ""} ${data.flagged ? "flow-card-flagged" : ""}`}
      p="md"
      withBorder
    >
      <Handle type="target" position={Position.Left} isConnectable={Boolean(data.connectable)} style={handleStyle} />
      <Badge size="xs" variant="light" color={data.flagged ? "red" : data.kind === "fact" ? "orange" : "teal"}>
        {data.kind === "fact" ? "Memory fact" : data.flagged ? `Step ${data.index} · Flagged` : `Step ${data.index}`}
      </Badge>
      <Text fw={600} size="sm" mt={8} lineClamp={2}>
        {data.title}
      </Text>
      <Text size="xs" c="dimmed" mt={8} lineClamp={2}>
        {data.detail}
      </Text>
      <Handle type="source" position={Position.Right} isConnectable={Boolean(data.connectable)} style={handleStyle} />
    </Paper>
  );
}
const nodeTypes = { card: Card };

export function Graph({
  row,
  selected,
  onSelect,
  onConnect,
  flaggedSteps,
}: {
  row: Row;
  selected: Selection | null;
  onSelect: (s: Selection) => void;
  onConnect?: (source: number, target: number, fact?: string) => void;
  flaggedSteps?: Set<number>;
}) {
  const connectable = Boolean(onConnect);
  const [focus, setFocus] = useState(false);
  const { nodes, edges } = useMemo(() => {
    const g = new graphlib.Graph()
      .setGraph({ rankdir: "LR", nodesep: 30, ranksep: 90, marginx: 35, marginy: 35 })
      .setDefaultEdgeLabel(() => ({}));
    const nodes: FlowNode[] = row.dataset_task.steps.map((s, i) => ({
      id: `step:${s.step_id}`,
      type: "card",
      width: 245,
      height: 155,
      data: {
        kind: "step",
        index: i + 1,
        title: s.name,
        detail: s.workload.user_turns[0],
        flagged: flaggedSteps?.has(i + 1) ?? false,
        connectable,
      },
      position: { x: 0, y: 0 },
    }));
    row.blueprint.dependencies.forEach((d) =>
      nodes.push({
        id: `fact:${d.dependency_id}`,
        type: "card",
        width: 245,
        height: 155,
        data: {
          kind: "fact",
          title: d.fact,
          detail: `Established in ${d.written_in_step_index} · used in ${d.read_in_step_indices.join(", ")}`,
          connectable,
        },
        position: { x: 0, y: 0 },
      }),
    );
    const edges = row.blueprint.dependencies.flatMap((d) => {
      const writer = row.dataset_task.steps[d.written_in_step_index - 1];
      return [
        ...(writer
          ? [
              {
                id: `${d.dependency_id}:write`,
                source: `step:${writer.step_id}`,
                target: `fact:${d.dependency_id}`,
                label: "establishes",
              },
            ]
          : []),
        ...d.read_in_step_indices.flatMap((i) =>
          row.dataset_task.steps[i - 1]
            ? [
                {
                  id: `${d.dependency_id}:read:${i}`,
                  source: `fact:${d.dependency_id}`,
                  target: `step:${row.dataset_task.steps[i - 1].step_id}`,
                  label: "recalls",
                },
              ]
            : [],
        ),
      ];
    });
    nodes.forEach((n) => g.setNode(n.id, { width: 245, height: 155 }));
    edges.forEach((e) => g.setEdge(e.source, e.target));
    layout(g);
    const active = selected ? `${selected.kind}:${selected.id}` : null;
    const related = new Set([
      active,
      ...edges.filter((e) => e.source === active || e.target === active).flatMap((e) => [e.source, e.target]),
    ]);
    return {
      nodes: nodes.map((n) => ({
        ...n,
        selected: n.id === active,
        style: { opacity: focus && active && !related.has(n.id) ? 0.25 : 1 },
        position: { x: g.node(n.id).x - 122.5, y: g.node(n.id).y - 77.5 },
      })),
      edges: edges.map((e) => ({
        ...e,
        type: "smoothstep",
        style: {
          stroke: related.has(e.source) && related.has(e.target) ? "#0d9488" : "#9ba9b4",
          strokeWidth: 1.8,
          opacity: focus && active && !(related.has(e.source) && related.has(e.target)) ? 0.15 : 1,
        },
        markerEnd: { type: MarkerType.ArrowClosed },
        labelStyle: { fontSize: 11, fill: "#566675" },
      })),
    };
  }, [row, selected, focus, flaggedSteps, connectable]);
  const stepIndex = (id: string) => row.dataset_task.steps.findIndex((s) => `step:${s.step_id}` === id) + 1;
  const allowed = (c: Connection | { source: string; target: string }) => {
    const target = stepIndex(c.target);
    const source =
      stepIndex(c.source) ||
      row.blueprint.dependencies.find((d) => `fact:${d.dependency_id}` === c.source)?.written_in_step_index ||
      0;
    return source > 0 && target > source;
  };
  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      fitView
      fitViewOptions={{ padding: 0.15 }}
      minZoom={0.15}
      maxZoom={1.5}
      nodesDraggable={false}
      deleteKeyCode={null}
      isValidConnection={allowed}
      onNodeClick={(_, n) => onSelect({ kind: n.data.kind, id: n.id.slice(n.id.indexOf(":") + 1) })}
      onEdgeClick={(_, e) => {
        const id = e.source.startsWith("fact:") ? e.source.slice(5) : e.target.slice(5);
        onSelect({ kind: "fact", id });
      }}
      onConnect={(c) => {
        if (!onConnect) return;
        const fact = row.blueprint.dependencies.find((d) => `fact:${d.dependency_id}` === c.source);
        onConnect(
          stepIndex(c.source) || fact!.written_in_step_index,
          stepIndex(c.target),
          fact?.dependency_id,
        );
      }}
    >
      <Background color="#ced7df" gap={22} />
      <Controls />
      <MiniMap pannable zoomable nodeColor={(n) => (n.data.kind === "fact" ? "#f6d7ab" : "#abdcd4")} />
      {connectable && (
        <Panel position="top-left">
          <Badge color="gray" variant="white">
            Drag a step or fact’s right port to a later step
          </Badge>
        </Panel>
      )}
      <Panel position="top-right">
        <Button size="xs" variant={focus ? "filled" : "default"} onClick={() => setFocus(!focus)}>
          Focus selection
        </Button>
      </Panel>
    </ReactFlow>
  );
}
