import { X } from "lucide-react";
import { Dialog as Primitive } from "radix-ui";
import type { ComponentProps, ReactNode } from "react";
import { cn } from "@/lib/utils";

export const Dialog = Primitive.Root;
export const DialogTrigger = Primitive.Trigger;
export const DialogClose = Primitive.Close;

type Props = Omit<ComponentProps<typeof Primitive.Content>, "title"> & { title: ReactNode; description: ReactNode };

/** Title and description are required so every dialog has an accessible name. */
export function DialogContent({ title, description, children, className, ...props }: Props) {
  return (
    <Primitive.Portal>
      <Primitive.Overlay className="fixed inset-0 z-40 bg-black/50" />
      <Primitive.Content className={cn("fixed top-1/2 left-1/2 z-50 max-h-[90dvh] w-[min(440px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 overflow-auto rounded-lg border border-input bg-popover p-6 shadow-xl", className)} {...props}>
        <Primitive.Title className="font-display text-lg font-semibold">{title}</Primitive.Title>
        <Primitive.Description className="mt-1 text-muted-foreground">{description}</Primitive.Description>
        {children}
        <Primitive.Close aria-label="Close" className="absolute top-3 right-3 cursor-pointer rounded-sm p-1 hover:bg-accent">
          <X className="size-4" />
        </Primitive.Close>
      </Primitive.Content>
    </Primitive.Portal>
  );
}
