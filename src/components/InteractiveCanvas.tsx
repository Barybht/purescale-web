import React, {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react';
import { clamp } from '../dsp/utils';
import { ViewMode } from '../types/purescale';

export interface InteractiveCanvasHandle {
  fitToWindow: () => void;
  zoomStep: (factor: number) => void;
  zoom100: () => void;
}

interface InteractiveCanvasProps {
  origCanvas: HTMLCanvasElement | null;
  enhCanvas: HTMLCanvasElement | null;
  viewMode: ViewMode;
  splitPos: number;
  theme: 'dark' | 'light';
  onSplitChange: (pos: number) => void;
  onZoomChange: (zoom: number, isFit: boolean) => void;
  onFileDrop: (file: File) => void;
  onFilesDrop?: (files: FileList) => void;
  isFullscreen?: boolean;
  children?: React.ReactNode;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

export const InteractiveCanvas = forwardRef<InteractiveCanvasHandle, InteractiveCanvasProps>(
  (
    {
      origCanvas,
      enhCanvas,
      viewMode,
      splitPos,
      theme,
      onSplitChange,
      onZoomChange,
      onFileDrop,
      onFilesDrop,
      isFullscreen = false,
      children,
    },
    ref
  ) => {
    const wrapRef = useRef<HTMLDivElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const splitRailRef = useRef<HTMLDivElement>(null);
    const rafRef = useRef<number | null>(null);
    const pendingSplitRef = useRef<number | null>(null);
    const onSplitChangeRef = useRef(onSplitChange);
    onSplitChangeRef.current = onSplitChange;
    const pointersRef = useRef<Map<number, { x: number; y: number; type: string }>>(new Map());
    const windowDragCleanupRef = useRef<(() => void) | null>(null);
    const [dragOver, setDragOver] = useState(false);
    const [isDraggingSplit, setIsDraggingSplit] = useState(false);

    const stateRef = useRef({
      zoom: 1.0,
      panX: 0,
      panY: 0,
      isFit: true,
      draggingDivider: false,
      dividerGrabMode: 'direct' as 'direct' | 'scrub',
      pendingSplitOrPan: false,
      draggingPan: false,
      splitStartPos: 0.5,
      dragStartX: 0,
      dragStartY: 0,
      pinching: false,
      pinchDist: 0,
      pinchMidX: 0,
      pinchMidY: 0,
      lastTapTime: 0,
      lastTapX: 0,
      lastTapY: 0,
      pointerMoved: false,
    });

    const propsRef = useRef({ origCanvas, enhCanvas, viewMode, splitPos, theme, isFullscreen });
    propsRef.current = { origCanvas, enhCanvas, viewMode, splitPos, theme, isFullscreen };

    const getActiveRef = useCallback((): HTMLCanvasElement | null => {
      const { origCanvas: o, enhCanvas: e, viewMode: vm } = propsRef.current;
      if (vm === 'original') return o;
      return e || o;
    }, []);

    const redrawNow = useCallback(() => {
      const canvas = canvasRef.current;
      const wrap = wrapRef.current;
      if (!canvas || !wrap) return;

      const {
        origCanvas: o,
        enhCanvas: e,
        viewMode: vm,
        splitPos: sp,
        theme: activeTheme,
        isFullscreen: full,
      } = propsRef.current;
      const active = vm === 'original' ? o : e || o;

      if (!active) {
        if (splitRailRef.current) splitRailRef.current.style.display = 'none';
        if (canvas.width !== 0 || canvas.height !== 0) {
          canvas.width = 0;
          canvas.height = 0;
        }
        return;
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = wrap.clientWidth;
      const ch = wrap.clientHeight;
      if (cw <= 0 || ch <= 0) return;

      const targetW = Math.round(cw * dpr);
      const targetH = Math.round(ch * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, cw, ch);

      const isDark = activeTheme === 'dark';
      const st = stateRef.current;
      const isInteracting = st.draggingPan || st.draggingDivider || st.pinching;
      const dispW = Math.max(1, Math.round(active.width * st.zoom));
      const dispH = Math.max(1, Math.round(active.height * st.zoom));
      const x1 = Math.round(st.panX);
      const y1 = Math.round(st.panY);

      ctx.imageSmoothingEnabled = st.zoom < 2.0;
      ctx.imageSmoothingQuality = st.zoom < 1.0 && !isInteracting ? 'high' : 'medium';

      // Drop shadow behind image (skipped during drags to keep rendering responsive)
      ctx.save();
      if (!isInteracting) {
        ctx.shadowColor = isDark ? 'rgba(0, 0, 0, 0.5)' : 'rgba(23, 32, 54, 0.18)';
        ctx.shadowBlur = 24;
        ctx.shadowOffsetY = 8;
      }
      ctx.fillStyle = isDark ? '#12151c' : '#ffffff';
      ctx.fillRect(x1, y1, dispW, dispH);
      ctx.restore();

      if (vm !== 'split' || !o || !e) {
        if (splitRailRef.current) splitRailRef.current.style.display = 'none';
        ctx.drawImage(active, x1, y1, dispW, dispH);
        ctx.restore();
        return;
      }

      // Split View comparison
      const dividerX = Math.round(dispW * sp);
      if (dividerX > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(x1, y1, dividerX, dispH);
        ctx.clip();
        ctx.drawImage(o, x1, y1, dispW, dispH);
        ctx.restore();
      }
      if (dividerX < dispW) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(x1 + dividerX, y1, dispW - dividerX, dispH);
        ctx.clip();
        ctx.drawImage(e, x1, y1, dispW, dispH);
        ctx.restore();
      }

      const divScreenX = x1 + dividerX;
      const topY = Math.max(0, y1);
      const bottomY = Math.min(ch, y1 + dispH);
      const dividerVisible = divScreenX >= -2 && divScreenX <= cw + 2 && bottomY > topY;

      if (splitRailRef.current) {
        if (dividerVisible) {
          splitRailRef.current.style.display = 'flex';
          splitRailRef.current.style.left = `${divScreenX}px`;
          splitRailRef.current.style.top = `${topY}px`;
          splitRailRef.current.style.height = `${bottomY - topY}px`;
        } else {
          splitRailRef.current.style.display = 'none';
        }
      }

      if (dividerVisible) {
        const primary = isDark ? '#a8c7fa' : '#2457b3';
        const pillBgOrig = isDark ? 'rgba(24, 28, 37, 0.88)' : 'rgba(255, 255, 255, 0.92)';
        const pillTextOrig = isDark ? '#e6e9f2' : '#171b24';
        const pillBgEnh = isDark ? 'rgba(31, 72, 133, 0.92)' : 'rgba(216, 229, 255, 0.94)';
        const pillTextEnh = isDark ? '#d8e6ff' : '#072969';

        // Outer contrast stroke for visibility on light and dark backgrounds
        ctx.strokeStyle = isDark ? 'rgba(6, 8, 12, 0.55)' : 'rgba(255, 255, 255, 0.72)';
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(divScreenX, topY);
        ctx.lineTo(divScreenX, bottomY);
        ctx.stroke();

        // Divider line
        ctx.strokeStyle = primary;
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        ctx.moveTo(divScreenX, topY);
        ctx.lineTo(divScreenX, bottomY);
        ctx.stroke();

        // Original / Enhanced labels
        const badgeH = 22;
        const badgeW = 68;
        const placeOutside = dispW < 260;
        const origX = placeOutside ? Math.max(10, x1 - badgeW - 12) : x1 + 10;
        const enhX = placeOutside ? Math.min(cw - badgeW - 10, x1 + dispW + 12) : x1 + dispW - 10 - badgeW;
        const badgeY = Math.max(full ? 74 : 22, topY + (placeOutside ? 14 : 22));
        const canFitBoth = placeOutside ? origX + badgeW < x1 - 4 && enhX > x1 + dispW + 4 : dispW >= 190;

        if (canFitBoth) {
          ctx.font = '600 11px "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';

          if (sp > 0.06 || placeOutside) {
            ctx.fillStyle = pillBgOrig;
            drawRoundedRect(ctx, origX, badgeY - badgeH / 2, badgeW, badgeH, 11);
            ctx.fill();
            ctx.fillStyle = pillTextOrig;
            ctx.fillText('Original', origX + badgeW / 2, badgeY + 0.5);
          }

          if (sp < 0.94 || placeOutside) {
            ctx.fillStyle = pillBgEnh;
            drawRoundedRect(ctx, enhX, badgeY - badgeH / 2, badgeW, badgeH, 11);
            ctx.fill();
            ctx.fillStyle = pillTextEnh;
            ctx.fillText('Enhanced', enhX + badgeW / 2, badgeY + 0.5);
          }
        }
      }

      ctx.restore();
    }, []);

    const scheduleRedraw = useCallback(() => {
      if (rafRef.current !== null) return;
      rafRef.current = window.requestAnimationFrame(() => {
        rafRef.current = null;
        if (pendingSplitRef.current !== null) {
          const nextSplit = pendingSplitRef.current;
          pendingSplitRef.current = null;
          onSplitChangeRef.current(nextSplit);
        }
        redrawNow();
      });
    }, [redrawNow]);

    useEffect(() => {
      const c = canvasRef.current;
      return () => {
        if (rafRef.current !== null) {
          window.cancelAnimationFrame(rafRef.current);
        }
        windowDragCleanupRef.current?.();
        pointersRef.current.clear();
        if (c) {
          c.width = 0;
          c.height = 0;
        }
      };
    }, []);

    const clampPan = useCallback(() => {
      const wrap = wrapRef.current;
      const active = getActiveRef();
      if (!wrap || !active) return;
      const cw = Math.max(1, wrap.clientWidth);
      const ch = Math.max(1, wrap.clientHeight);
      const st = stateRef.current;
      const dispW = Math.max(1, Math.round(active.width * st.zoom));
      const dispH = Math.max(1, Math.round(active.height * st.zoom));
      const margin = cw < 560 ? 52 : 80;
      st.panX = Math.min(cw - margin, Math.max(margin - dispW, st.panX));
      st.panY = Math.min(ch - margin, Math.max(margin - dispH, st.panY));
    }, [getActiveRef]);

    const fitToWindow = useCallback(() => {
      const wrap = wrapRef.current;
      const active = getActiveRef();
      if (!wrap || !active) {
        scheduleRedraw();
        return;
      }
      const cw = wrap.clientWidth;
      const ch = wrap.clientHeight;
      if (cw <= 10 || ch <= 10) return;
      const isMobileDock = typeof window !== 'undefined' && window.innerWidth <= 860;
      const isCompact = cw < 560 || ch < 360;
      const full = propsRef.current.isFullscreen;
      const padX = isCompact ? 10 : isMobileDock ? 18 : 48;
      const padTop = full ? (isMobileDock ? 62 : 58) : isCompact ? 10 : isMobileDock ? 16 : 32;
      const padBottom = isMobileDock ? (full ? 12 : padTop) : full ? 114 : 98;
      const availW = Math.max(10, cw - padX * 2);
      const availH = Math.max(10, ch - padTop - padBottom);
      const scaleW = availW / active.width;
      const scaleH = availH / active.height;
      const st = stateRef.current;
      st.zoom = Math.max(0.01, Math.min(scaleW, scaleH));
      st.panX = (cw - active.width * st.zoom) / 2;
      st.panY = padTop + (availH - active.height * st.zoom) / 2;
      st.isFit = true;
      onZoomChange(st.zoom, true);
      redrawNow();
    }, [getActiveRef, onZoomChange, redrawNow, scheduleRedraw]);

    const zoomAt = useCallback(
      (cx: number, cy: number, factor: number) => {
        const active = getActiveRef();
        if (!active) return;
        const st = stateRef.current;
        st.isFit = false;
        const newZoom = clamp(st.zoom * factor, 0.01, 20.0);
        const ratio = newZoom / st.zoom;
        st.zoom = newZoom;
        st.panX = cx - (cx - st.panX) * ratio;
        st.panY = cy - (cy - st.panY) * ratio;
        clampPan();
        onZoomChange(st.zoom, false);
        scheduleRedraw();
      },
      [clampPan, getActiveRef, onZoomChange, scheduleRedraw]
    );

    const zoomStep = useCallback(
      (factor: number) => {
        const wrap = wrapRef.current;
        if (!wrap) return;
        zoomAt(wrap.clientWidth / 2, wrap.clientHeight / 2, factor);
      },
      [zoomAt]
    );

    const zoom100 = useCallback(() => {
      const wrap = wrapRef.current;
      const active = getActiveRef();
      if (!wrap || !active) return;
      const st = stateRef.current;
      st.isFit = false;
      const cx = wrap.clientWidth / 2;
      const cy = wrap.clientHeight / 2;
      const ratio = 1.0 / st.zoom;
      st.zoom = 1.0;
      st.panX = cx - (cx - st.panX) * ratio;
      st.panY = cy - (cy - st.panY) * ratio;
      clampPan();
      onZoomChange(1.0, false);
      redrawNow();
    }, [clampPan, getActiveRef, onZoomChange, redrawNow]);

    useImperativeHandle(ref, () => ({ fitToWindow, zoomStep, zoom100 }), [
      fitToWindow,
      zoomStep,
      zoom100,
    ]);

    const prevOrigRef = useRef<HTMLCanvasElement | null>(null);
    useEffect(() => {
      const isNewSource = origCanvas !== null && origCanvas !== prevOrigRef.current;
      prevOrigRef.current = origCanvas;
      if (isNewSource || stateRef.current.isFit) {
        fitToWindow();
      } else {
        scheduleRedraw();
      }
    }, [origCanvas, enhCanvas, viewMode, isFullscreen, fitToWindow, scheduleRedraw]);

    useEffect(() => {
      scheduleRedraw();
    }, [splitPos, theme, scheduleRedraw]);

    useEffect(() => {
      const wrap = wrapRef.current;
      if (!wrap) return;
      const obs = new ResizeObserver(() => {
        if (stateRef.current.isFit) fitToWindow();
        else scheduleRedraw();
      });
      obs.observe(wrap);
      return () => obs.disconnect();
    }, [fitToWindow, scheduleRedraw]);

    const getDividerScreenX = (): number | null => {
      const { origCanvas: o, enhCanvas: e, viewMode: vm, splitPos: sp } = propsRef.current;
      if (vm !== 'split' || !o || !e) return null;
      const st = stateRef.current;
      const dispW = Math.max(1, Math.round(e.width * st.zoom));
      return Math.round(st.panX) + Math.round(dispW * sp);
    };

    const getSplitHitRadius = (pointerType: string) => (pointerType === 'touch' ? 44 : 30);

    const updateSplitPos = useCallback(
      (next: number, immediate = false) => {
        const clamped = clamp(next, 0, 1);
        propsRef.current.splitPos = clamped;
        if (immediate) {
          pendingSplitRef.current = null;
          onSplitChangeRef.current(clamped);
        } else {
          pendingSplitRef.current = clamped;
        }
        scheduleRedraw();
      },
      [scheduleRedraw]
    );

    const handleSplitRailPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      const canvas = canvasRef.current;
      const active = getActiveRef();
      if (!canvas || !active) return;

      e.stopPropagation();
      e.preventDefault();
      windowDragCleanupRef.current?.();

      const st = stateRef.current;
      st.draggingDivider = true;
      st.dividerGrabMode = 'direct';
      st.pendingSplitOrPan = false;
      st.draggingPan = false;
      setIsDraggingSplit(true);

      const pointerId = e.pointerId;
      const updateFromClientX = (clientX: number) => {
        const c = canvasRef.current;
        const img = getActiveRef();
        if (!c || !img) return;
        const rect = c.getBoundingClientRect();
        const mx = clientX - rect.left;
        const dispW = Math.max(1, Math.round(img.width * stateRef.current.zoom));
        const rel = (mx - Math.round(stateRef.current.panX)) / dispW;
        updateSplitPos(rel);
      };

      const onWindowMove = (ev: PointerEvent) => {
        if (ev.pointerId !== pointerId) return;
        ev.preventDefault();
        updateFromClientX(ev.clientX);
      };

      const cleanup = (ev?: PointerEvent) => {
        if (ev && ev.pointerId !== pointerId) return;
        window.removeEventListener('pointermove', onWindowMove);
        window.removeEventListener('pointerup', cleanup);
        window.removeEventListener('pointercancel', cleanup);
        windowDragCleanupRef.current = null;
        stateRef.current.draggingDivider = false;
        setIsDraggingSplit(false);
        if (pendingSplitRef.current !== null) {
          const finalSplit = pendingSplitRef.current;
          pendingSplitRef.current = null;
          onSplitChangeRef.current(finalSplit);
        }
        scheduleRedraw();
      };

      window.addEventListener('pointermove', onWindowMove, { passive: false });
      window.addEventListener('pointerup', cleanup);
      window.addEventListener('pointercancel', cleanup);
      windowDragCleanupRef.current = () => cleanup();
    };

    const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      if (!getActiveRef()) return;

      const rect = e.currentTarget.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const pointers = pointersRef.current;
      pointers.set(e.pointerId, { x: mx, y: my, type: e.pointerType });

      const st = stateRef.current;

      if (pointers.size === 2) {
        windowDragCleanupRef.current?.();
        const [p0, p1] = Array.from(pointers.values());
        st.pinching = true;
        st.draggingDivider = false;
        st.pendingSplitOrPan = false;
        st.draggingPan = false;
        st.pointerMoved = true;
        st.pinchDist = Math.max(10, Math.hypot(p1.x - p0.x, p1.y - p0.y));
        st.pinchMidX = (p0.x + p1.x) * 0.5;
        st.pinchMidY = (p0.y + p1.y) * 0.5;
        setIsDraggingSplit(false);

        const onPinchWindowEnd = (ev: PointerEvent) => {
          if (!pointersRef.current.has(ev.pointerId)) return;
          pointersRef.current.delete(ev.pointerId);
          if (pointersRef.current.size < 2) {
            stateRef.current.pinching = false;
            window.removeEventListener('pointerup', onPinchWindowEnd);
            window.removeEventListener('pointercancel', onPinchWindowEnd);
            if (windowDragCleanupRef.current === pinchCleanup) {
              windowDragCleanupRef.current = null;
            }
          }
          if (pointersRef.current.size === 1) {
            const rem = Array.from(pointersRef.current.values())[0];
            stateRef.current.draggingPan = true;
            stateRef.current.dragStartX = rem.x;
            stateRef.current.dragStartY = rem.y;
          } else if (pointersRef.current.size === 0) {
            stateRef.current.draggingPan = false;
          }
        };
        const pinchCleanup = () => {
          window.removeEventListener('pointerup', onPinchWindowEnd);
          window.removeEventListener('pointercancel', onPinchWindowEnd);
          windowDragCleanupRef.current = null;
        };
        window.addEventListener('pointerup', onPinchWindowEnd);
        window.addEventListener('pointercancel', onPinchWindowEnd);
        windowDragCleanupRef.current = pinchCleanup;
        return;
      }

      if (pointers.size > 2) return;

      windowDragCleanupRef.current?.();

      const divX = getDividerScreenX();
      const hitRadius = getSplitHitRadius(e.pointerType);
      st.pinching = false;
      st.pointerMoved = false;
      st.dragStartX = mx;
      st.dragStartY = my;

      if (divX !== null && Math.abs(mx - divX) <= hitRadius) {
        st.draggingDivider = true;
        st.dividerGrabMode = 'direct';
        st.pendingSplitOrPan = false;
        st.draggingPan = false;
        setIsDraggingSplit(true);
        e.currentTarget.style.cursor = 'ew-resize';
      } else if (divX !== null && st.isFit) {
        st.draggingDivider = false;
        st.pendingSplitOrPan = true;
        st.draggingPan = false;
        st.splitStartPos = propsRef.current.splitPos;
        e.currentTarget.style.cursor = 'ew-resize';
      } else {
        st.draggingDivider = false;
        st.pendingSplitOrPan = false;
        st.draggingPan = true;
        e.currentTarget.style.cursor = 'grabbing';
      }

      const activeId = e.pointerId;
      const onWindowMove = (ev: PointerEvent) => {
        if (ev.pointerId !== activeId || pointersRef.current.size >= 2) return;
        const c = canvasRef.current;
        if (!c) return;
        const r = c.getBoundingClientRect();
        const curX = ev.clientX - r.left;
        const curY = ev.clientY - r.top;
        pointersRef.current.set(activeId, { x: curX, y: curY, type: ev.pointerType });

        if (st.pendingSplitOrPan) {
          const dx = curX - st.dragStartX;
          const dy = curY - st.dragStartY;
          if (Math.hypot(dx, dy) > 5) {
            st.pendingSplitOrPan = false;
            st.pointerMoved = true;
            if (Math.abs(dx) * 1.15 >= Math.abs(dy)) {
              st.draggingDivider = true;
              st.dividerGrabMode = 'scrub';
              setIsDraggingSplit(true);
            } else {
              st.draggingPan = true;
            }
          } else {
            return;
          }
        }

        if (st.draggingDivider) {
          const active = getActiveRef();
          if (active) {
            const dispW = Math.max(1, Math.round(active.width * st.zoom));
            const rel =
              st.dividerGrabMode === 'scrub'
                ? st.splitStartPos + (curX - st.dragStartX) / dispW
                : (curX - Math.round(st.panX)) / dispW;
            st.pointerMoved = true;
            updateSplitPos(rel);
          }
          c.style.cursor = 'ew-resize';
          return;
        }

        if (st.draggingPan) {
          const dx = curX - st.dragStartX;
          const dy = curY - st.dragStartY;
          if (Math.abs(dx) > 1.5 || Math.abs(dy) > 1.5) {
            st.isFit = false;
            st.pointerMoved = true;
            onZoomChange(st.zoom, false);
          }
          st.dragStartX = curX;
          st.dragStartY = curY;
          st.panX += dx;
          st.panY += dy;
          clampPan();
          scheduleRedraw();
          c.style.cursor = 'grabbing';
        }
      };

      const finishWindowDrag = (ev?: PointerEvent) => {
        if (ev && ev.pointerId !== activeId) return;
        window.removeEventListener('pointermove', onWindowMove);
        window.removeEventListener('pointerup', finishWindowDrag);
        window.removeEventListener('pointercancel', finishWindowDrag);
        windowDragCleanupRef.current = null;

        if (!pointersRef.current.has(activeId)) return;
        const c = canvasRef.current;
        const r = c?.getBoundingClientRect();
        const curX = ev && r ? ev.clientX - r.left : st.dragStartX;
        const curY = ev && r ? ev.clientY - r.top : st.dragStartY;
        pointersRef.current.delete(activeId);

        const wasInteracting = st.draggingDivider || st.draggingPan || st.pinching;
        if (pointersRef.current.size === 0) {
          if (ev && ev.pointerType === 'touch' && ev.type === 'pointerup' && !st.pointerMoved) {
            const now = Date.now();
            if (
              now - st.lastTapTime < 280 &&
              Math.hypot(curX - st.lastTapX, curY - st.lastTapY) < 34
            ) {
              const curDivX = getDividerScreenX();
              if (curDivX !== null && Math.abs(curX - curDivX) <= 44) {
                updateSplitPos(0.5);
              } else {
                fitToWindow();
              }
              st.lastTapTime = 0;
            } else {
              st.lastTapTime = now;
              st.lastTapX = curX;
              st.lastTapY = curY;
            }
          }

          st.draggingDivider = false;
          st.pendingSplitOrPan = false;
          st.draggingPan = false;
          st.pinching = false;
          setIsDraggingSplit(false);

          if (c && ev && ev.pointerType !== 'touch') {
            const curDivX = getDividerScreenX();
            if (curDivX !== null && Math.abs(curX - curDivX) <= 30) {
              c.style.cursor = 'ew-resize';
            } else if (getActiveRef()) {
              c.style.cursor = 'grab';
            } else {
              c.style.cursor = 'default';
            }
          }
          if (wasInteracting) scheduleRedraw();
        }
      };

      window.addEventListener('pointermove', onWindowMove);
      window.addEventListener('pointerup', finishWindowDrag);
      window.addEventListener('pointercancel', finishWindowDrag);
      windowDragCleanupRef.current = () => {
        window.removeEventListener('pointermove', onWindowMove);
        window.removeEventListener('pointerup', finishWindowDrag);
        window.removeEventListener('pointercancel', finishWindowDrag);
        windowDragCleanupRef.current = null;
      };
    };

    const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const st = stateRef.current;
      const pointers = pointersRef.current;

      if (!pointers.has(e.pointerId)) {
        if (e.pointerType !== 'touch') {
          const divX = getDividerScreenX();
          if (divX !== null && Math.abs(mx - divX) <= 30) {
            e.currentTarget.style.cursor = 'ew-resize';
          } else if (getActiveRef()) {
            e.currentTarget.style.cursor = 'grab';
          } else {
            e.currentTarget.style.cursor = 'default';
          }
        }
        return;
      }

      pointers.set(e.pointerId, { x: mx, y: my, type: e.pointerType });

      if (pointers.size >= 2) {
        const [p0, p1] = Array.from(pointers.values());
        const dist = Math.max(10, Math.hypot(p1.x - p0.x, p1.y - p0.y));
        const midX = (p0.x + p1.x) * 0.5;
        const midY = (p0.y + p1.y) * 0.5;

        if (st.pinching && st.pinchDist > 0) {
          const factor = dist / st.pinchDist;
          const dx = midX - st.pinchMidX;
          const dy = midY - st.pinchMidY;
          st.isFit = false;
          const newZoom = clamp(st.zoom * factor, 0.01, 20.0);
          const ratio = newZoom / st.zoom;
          st.zoom = newZoom;
          st.panX = midX - (midX - (st.panX + dx)) * ratio;
          st.panY = midY - (midY - (st.panY + dy)) * ratio;
          clampPan();
          onZoomChange(st.zoom, false);
          scheduleRedraw();
        }
        st.pinching = true;
        st.pinchDist = dist;
        st.pinchMidX = midX;
        st.pinchMidY = midY;
        st.pointerMoved = true;
      }
    };

    const finishPointerDrag = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const pointers = pointersRef.current;
      const st = stateRef.current;
      if (!pointers.has(e.pointerId)) return;
      if (!st.pinching && pointers.size <= 1) return;

      pointers.delete(e.pointerId);

      if (pointers.size === 1 && st.pinching) {
        const remaining = Array.from(pointers.values())[0];
        st.pinching = false;
        st.draggingDivider = false;
        st.pendingSplitOrPan = false;
        st.draggingPan = true;
        st.dragStartX = remaining.x;
        st.dragStartY = remaining.y;
      } else if (pointers.size === 0) {
        windowDragCleanupRef.current?.();
        st.draggingDivider = false;
        st.pendingSplitOrPan = false;
        st.draggingPan = false;
        st.pinching = false;
        setIsDraggingSplit(false);
      }
    };

    const handleDoubleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const divX = getDividerScreenX();
      if (divX !== null && Math.abs(mx - divX) <= 30) {
        updateSplitPos(0.5);
      } else {
        fitToWindow();
      }
    };

    const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
      if (!getActiveRef()) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      zoomAt(mx, my, e.deltaY < 0 ? 1.15 : 0.85);
    };

    return (
      <div
        ref={wrapRef}
        className={`m3-canvas-wrap${dragOver ? ' dragover' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          if (onFilesDrop && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            onFilesDrop(e.dataTransfer.files);
            return;
          }
          const file = e.dataTransfer.files?.[0];
          if (file && file.type.startsWith('image/')) {
            onFileDrop(file);
          }
        }}
      >
        <canvas
          ref={canvasRef}
          className="m3-canvas"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={finishPointerDrag}
          onPointerCancel={finishPointerDrag}
          onDoubleClick={handleDoubleClick}
          onWheel={handleWheel}
        />
        <div
          ref={splitRailRef}
          className={`m3-canvas-split-rail${isDraggingSplit ? ' dragging' : ''}`}
          role="slider"
          tabIndex={viewMode === 'split' && origCanvas && enhCanvas ? 0 : -1}
          aria-label="Split comparison divider"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(splitPos * 100)}
          style={{ display: 'none' }}
          onPointerDown={handleSplitRailPointerDown}
          onDoubleClick={(e) => {
            e.stopPropagation();
            updateSplitPos(0.5);
          }}
          onKeyDown={(e) => {
            if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
              e.preventDefault();
              const step = e.shiftKey ? 0.1 : 0.02;
              updateSplitPos(splitPos + (e.key === 'ArrowLeft' ? -step : step));
            }
          }}
        >
          <span className="m3-canvas-split-thumb" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="9 7 4 12 9 17" />
              <polyline points="15 7 20 12 15 17" />
            </svg>
          </span>
        </div>
        {children}
      </div>
    );
  }
);
