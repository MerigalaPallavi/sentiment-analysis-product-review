#!/bin/bash
# Real Hadoop execution. Usage: run_hadoop.sh <local_input.csv> <local_output.tsv>
set -e
IN="$1"; OUT="$2"; HERE="$(cd "$(dirname "$0")" && pwd)"
hdfs dfs -mkdir -p /reviews/input
hdfs dfs -put -f "$IN" /reviews/input/reviews.csv
hdfs dfs -rm -r -f /reviews/output
hadoop jar $HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-*.jar \
  -files "$HERE/mapper.py,$HERE/reducer.py" \
  -mapper "python3 mapper.py" -reducer "python3 reducer.py" \
  -input /reviews/input/reviews.csv -output /reviews/output
rm -f "$OUT"; hdfs dfs -getmerge /reviews/output "$OUT"
